"""Roof microbenchmarks (P3-AC2): arithmetic and the saved run, on CPU (tiny sizes)."""

import json
import subprocess

import pytest

from llmserve.profiling import roofs
from tests.test_runner import repo  # noqa: F401 (fixture)


def test_measure_cpu_small_has_three_repeats_and_consistent_units():
    r = roofs.measure("cpu", copy_mib=8, sizes=[64, 128], repeats=3, iters=2, warmup=1)
    c = r["memory"]["copy"]
    assert len(c["gbps"]["repeats"]) == 3 and c["bytes_per_iter"] == 2 * 8 * 2**20
    # GB/s = bytes / seconds / 1e9 for every repeat
    for t, g in zip(c["s_per_iter"]["repeats"], c["gbps"]["repeats"], strict=True):
        assert g == pytest.approx(c["bytes_per_iter"] / t / 1e9)
    m = r["matmul"]["128"]
    assert m["flops_per_iter"] == 2 * 128**3
    for t, f in zip(m["s_per_iter"]["repeats"], m["tflops"]["repeats"], strict=True):
        assert f == pytest.approx(2 * 128**3 / t / 1e12)
    best = max(r["matmul"].values(), key=lambda x: x["tflops"]["median"])
    assert r["roofs"]["fp16_tflops"] == best["tflops"]["median"]
    assert r["roofs"]["bandwidth_gbps"] == c["gbps"]["median"]
    assert r["roofs"]["ridge_flop_per_byte"] == pytest.approx(
        r["roofs"]["fp16_tflops"] * 1e12 / (r["roofs"]["bandwidth_gbps"] * 1e9))


def test_timing_synchronises_before_and_after(monkeypatch):
    calls = []
    monkeypatch.setattr(roofs, "sync", lambda d: calls.append("sync"))
    roofs._time(lambda: calls.append("work"), "cuda", 3)
    assert calls == ["sync", "work", "work", "work", "sync"]


def test_run_roofs_saves_a_valid_run(repo):  # noqa: F811
    rd = roofs.run_roofs(repo, exp_id="it-roofs", device="cpu", copy_mib=8, sizes=[64], iters=2, log=lambda s: None)
    assert {"meta.json", "roofs.json", "gpu.csv"} <= {p.name for p in rd.iterdir()}
    r = roofs.validate_roofs_dir(rd)
    assert r["bandwidth_gbps"] > 0
    meta = json.loads((rd / "meta.json").read_text())
    assert meta["config"]["kind"] == "roofs" and meta["config"]["repeats"] == 3
    assert json.loads((rd / "roofs.json").read_text())["gpu"]["n_samples"] > 0
    assert "it-roofs" in (repo / "results" / "runs_index.csv").read_text()
    with pytest.raises(ValueError):
        roofs.run_roofs(repo, exp_id="it-roofs", device="cpu", repeats=2)
    subprocess.run(["git", "status"], cwd=repo, check=True, capture_output=True)


# --- v1.7 (SPEC 8.4, ARCH 5): sustained card test -----------------------------------------------------------------

SUSTAINED_FIELDS = {"device", "uuid", "duration_s", "tflops", "sm_clock_mhz_p50", "power_w_p50", "temp_c_p50",
                    "throttle_reasons"}


def _rows(device, t0_ns, clocks, power=70.0, temp=78, mask=4, step_ns=100_000_000):
    return [{"t_ns": str(t0_ns + k * step_ns), "source": "nvml", "device": str(device), "sm_clock_mhz": str(c),
             "power_w": str(power), "temp_c": str(temp), "throttle_reasons": str(mask)} for k, c in enumerate(clocks)]


def test_sustained_stats_medians_over_the_device_window_only():
    rows = (_rows(0, 0, [1590, 900, 600, 600, 610, 1590], mask=4)
            + _rows(1, 0, [1000, 1000, 1000, 1000, 1000, 1000], power=30.0, mask=0))
    # window covers samples 1..4 of device 0 (100 ms steps): clocks 900, 600, 600, 610 -> median 605
    s = roofs.sustained_stats(rows, device=0, t_from_ns=100_000_000, t_to_ns=400_000_000)
    assert s["sm_clock_mhz_p50"] == 605
    assert s["power_w_p50"] == 70.0 and s["temp_c_p50"] == 78
    assert s["throttle_reasons"] == ["sw_power_cap"]
    assert s["throttle_share"] == {"sw_power_cap": 1.0}
    assert s["n_samples"] == 4


def test_sustained_stats_reason_needs_a_majority_of_samples():
    rows = _rows(0, 0, [600] * 4, mask=4) + _rows(0, 400_000_000, [600], mask=4 | 0x20)
    s = roofs.sustained_stats(rows, device=0, t_from_ns=0, t_to_ns=10**9)
    assert s["throttle_reasons"] == ["sw_power_cap"]
    assert s["throttle_share"] == {"sw_power_cap": 1.0, "sw_thermal_slowdown": 0.2}


def test_sustained_stats_without_gpu_samples_is_empty_not_an_error():
    s = roofs.sustained_stats([{"t_ns": "5", "source": "mac", "device": "0", "sm_clock_mhz": ""}], device=0,
                              t_from_ns=0, t_to_ns=10)
    assert s["sm_clock_mhz_p50"] is None and s["throttle_reasons"] == [] and s["n_samples"] == 1


def test_sustained_matmul_runs_for_the_duration_and_counts_flops(monkeypatch):
    syncs = []
    monkeypatch.setattr(roofs, "sync", lambda d: syncs.append(d))
    r = roofs.sustained_matmul("cpu", duration_s=0.3, n=32, chunk=4)
    assert r["duration_s"] >= 0.3
    assert r["n"] == 32 and r["iters"] % 4 == 0 and r["iters"] > 0
    assert r["tflops"] == pytest.approx(r["iters"] * 2 * 32**3 / r["duration_s"] / 1e12)
    # the clock is read only after a synchronise: one before the loop, one after every chunk
    assert len(syncs) == 1 + r["iters"] // 4
    assert r["t_from_ns"] < r["t_to_ns"]


def test_run_roofs_sustained_writes_one_entry_per_device_with_arch_fields(repo):  # noqa: F811
    rd = roofs.run_roofs(repo, exp_id="it-roofs-s", device="cpu", copy_mib=8, sizes=[64], iters=2,
                         sustained=True, sustained_s=0.3, sustained_n=32, log=lambda s: None)
    r = json.loads((rd / "roofs.json").read_text())
    assert isinstance(r["sustained"], list) and len(r["sustained"]) == 1
    e = r["sustained"][0]
    assert SUSTAINED_FIELDS <= set(e)
    assert e["duration_s"] >= 0.3 and e["tflops"] > 0 and e["device"] == "cpu"
    meta = json.loads((rd / "meta.json").read_text())
    assert meta["config"]["sustained"] == {"duration_s": 0.3, "n": 32, "devices": ["cpu"]}
    roofs.validate_roofs_dir(rd)


def test_validate_rejects_a_short_sustained_test_on_cuda(repo, monkeypatch):  # noqa: F811
    rd = roofs.run_roofs(repo, exp_id="it-roofs-s2", device="cpu", copy_mib=8, sizes=[64], iters=2,
                         sustained=True, sustained_s=0.2, sustained_n=32, log=lambda s: None)
    p = rd / "roofs.json"
    r = json.loads(p.read_text())
    r["sustained"][0]["device"] = "cuda:0"
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="60"):
        roofs.validate_roofs_dir(rd)


def test_sustained_devices_lists_every_visible_cuda_gpu():
    assert roofs.sustained_devices("cuda", cuda_count=2) == ["cuda:0", "cuda:1"]
    assert roofs.sustained_devices("mps", cuda_count=0) == ["mps"]


def test_run_roofs_refuses_a_short_sustained_test_on_cuda_before_running(repo, monkeypatch):  # noqa: F811
    with pytest.raises(ValueError, match="60"):
        roofs.run_roofs(repo, exp_id="it-roofs-s3", device="cuda", sustained=True, sustained_s=10)
