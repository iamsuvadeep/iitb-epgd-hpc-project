"""Telemetry sampler and profiler window helper (P2-AC7)."""

import csv
import json
import os
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from llmserve.profiling import window
from llmserve.telemetry import gpu

SMI_OUT = """0, 87, 61, 9876, 15360, 64.12, 1590
1, 3, 0, 105, 15360, [N/A], 300
"""


def test_nvidia_smi_path_with_mocked_command():
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(stdout=SMI_OUT)

    s = gpu.NvidiaSmiSampler(run=fake_run)
    rows = s.sample()
    assert calls[0][0] == "nvidia-smi" and "--format=csv,noheader,nounits" in calls[0]
    assert rows[0] == {"device": 0, "gpu_util_pct": 87.0, "mem_util_pct": 61.0, "mem_used_mb": 9876.0,
                       "mem_total_mb": 15360.0, "power_w": 64.12, "sm_clock_mhz": 1590.0, "temp_c": None,
                       "throttle_reasons": None}  # an older 7-field query still parses (v1.3 columns empty)
    assert rows[1]["power_w"] is None  # "[N/A]" -> empty, never a made-up number


def test_nvml_path_with_mocked_library():
    class FakeNvml:
        NVML_CLOCK_SM = 1

        def nvmlInit(self):
            pass

        def nvmlDeviceGetCount(self):
            return 1

        def nvmlDeviceGetHandleByIndex(self, i):
            return f"h{i}"

        def nvmlDeviceGetUtilizationRates(self, h):
            return SimpleNamespace(gpu=95, memory=70)

        def nvmlDeviceGetMemoryInfo(self, h):
            return SimpleNamespace(used=2 * 1024**3, total=16 * 1024**3)

        def nvmlDeviceGetPowerUsage(self, h):
            return 65000  # mW

        def nvmlDeviceGetClockInfo(self, h, kind):
            return 1590

    rows = gpu.NvmlSampler(nvml=FakeNvml()).sample()
    assert rows == [{"device": 0, "gpu_util_pct": 95, "mem_util_pct": 70, "mem_used_mb": 2048.0,
                     "mem_total_mb": 16384.0, "power_w": 65.0, "sm_clock_mhz": 1590, "temp_c": None,
                     "throttle_reasons": None}]  # library without temperature/throttle calls: empty, not invented

    class FakeNvml13(FakeNvml):
        NVML_TEMPERATURE_GPU = 0

        def nvmlDeviceGetTemperature(self, h, kind):
            return 71

        def nvmlDeviceGetCurrentClocksThrottleReasons(self, h):
            return 0x4  # SW power cap

    r = gpu.NvmlSampler(nvml=FakeNvml13()).sample()[0]
    assert r["temp_c"] == 71 and r["throttle_reasons"] == 4


def test_run_sampler_rate_and_summary(tmp_path):
    out = tmp_path / "gpu.csv"

    class Mock:
        source = "nvidia-smi"

        def sample(self):
            return gpu.parse_smi(SMI_OUT)[:1]

    t = time.perf_counter()
    n = gpu.run_sampler(out, hz=20, sampler=Mock(), max_samples=10)
    assert n == 10 and time.perf_counter() - t == pytest.approx(0.45, abs=0.15)  # 9 periods of 50 ms
    rows = list(csv.DictReader(open(out)))
    assert list(rows[0].keys()) == gpu.COLUMNS and len(rows) == 10
    s = gpu.summarize_csv(out)
    assert s["n_samples"] == 10 and s["achieved_hz"] == pytest.approx(20, rel=0.2)
    assert s["gpu_util_mean_pct"] == 87.0 and s["mem_used_peak_mb"] == 9876.0 and s["source"] == "nvidia-smi"


def test_mac_fallback_sampler_process(tmp_path):
    """The sampler as its own process, watching this test process; stopped by SIGTERM like the runner does."""
    out = tmp_path / "gpu.csv"
    p = subprocess.Popen([sys.executable, "-m", "llmserve.telemetry.gpu", "--out", str(out), "--hz", "10",
                          "--pid", str(os.getpid())], stdout=subprocess.PIPE, text=True)
    time.sleep(1.5)
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=10) == 0
    rows = list(csv.DictReader(open(out)))
    assert len(rows) >= 8
    if sys.platform == "darwin":
        assert rows[0]["source"] == "mac"
        assert float(rows[-1]["proc_rss_mb"]) > 10 and float(rows[-1]["host_mem_used_mb"]) > 100
    s = gpu.summarize_csv(out)
    assert s["achieved_hz"] >= 5  # SPEC 8.3


def test_profile_window_writes_valid_trace_cpu(tmp_path):
    import torch

    with window.ProfileWindow(tmp_path, "cpu"):
        a = torch.randn(64, 64)
        (a @ a).sum().item()
    data = json.loads((tmp_path / "cpu.pt.trace.json").read_text())
    names = {e.get("name") for e in data["traceEvents"]}
    assert "aten::mm" in names or "aten::matmul" in names


def test_profile_window_on_mps(tmp_path):
    import torch

    if not torch.backends.mps.is_available():
        pytest.skip("no MPS")
    with window.ProfileWindow(tmp_path, "mps"):
        a = torch.randn(64, 64, device="mps")
        (a @ a).sum().item()
    data = json.loads((tmp_path / "mps.pt.trace.json").read_text())
    assert any(e.get("name", "").startswith("aten::") for e in data["traceEvents"])


def test_timed_profiler_window(tmp_path):
    import torch

    tp = window.TimedProfiler(tmp_path, start_s=0.05, duration_s=0.1, name="timed")
    t = time.perf_counter()
    while time.perf_counter() - t < 0.3:
        torch.ones(8).sum()
        tp.tick()
    assert tp.state == "done"
    json.loads((tmp_path / "timed.pt.trace.json").read_text())


def test_summary_restricted_to_the_serving_device(tmp_path):
    """P3 finding: on a 2xT4 machine the idle second GPU halved every mean in summary.json. The runner now passes
    the backend's device index, and only that device's rows are aggregated."""
    out = tmp_path / "gpu.csv"

    class Mock:
        source = "nvidia-smi"

        def sample(self):
            return gpu.parse_smi(SMI_OUT)  # device 0 busy (87 %), device 1 idle (3 %)

    gpu.run_sampler(out, hz=50, sampler=Mock(), max_samples=4)
    both = gpu.summarize_csv(out)
    assert both["devices"] == ["0", "1"] and both["gpu_util_mean_pct"] == 45.0
    only0 = gpu.summarize_csv(out, devices=["0"])
    assert only0["devices"] == ["0"] and only0["gpu_util_mean_pct"] == 87.0 and only0["mem_used_peak_mb"] == 9876.0
    assert only0["n_samples"] == 4 and only0["power_mean_w"] == 64.12


def test_telemetry_device_index():
    assert gpu.device_index("cuda") == "0" and gpu.device_index("cuda:1") == "1"
    assert gpu.device_index("mps") is None and gpu.device_index("cpu") is None and gpu.device_index(None) is None


SMI_OUT_V13 = """0, 87, 61, 9876, 15360, 64.12, 735, 74, 0x0000000000000004
1, 3, 0, 105, 15360, [N/A], 300, 41, 0x0000000000000001
"""


def test_temperature_and_throttle_reasons():
    """SPEC 8.3 (v1.3, SHOULD): temperature and active clock-throttle reasons, so a slow card can be explained."""
    rows = gpu.parse_smi(SMI_OUT_V13)
    assert rows[0]["temp_c"] == 74.0 and rows[0]["throttle_reasons"] == 4 and rows[0]["sm_clock_mhz"] == 735.0
    assert rows[1]["throttle_reasons"] == 1
    assert gpu.throttle_names(0x4 | 0x40) == ["sw_power_cap", "hw_thermal_slowdown"]
    assert gpu.throttle_names(0) == [] and gpu.throttle_names(None) == []
    assert "temperature.gpu" in gpu.SMI_FIELDS and "clocks_throttle_reasons.active" in gpu.SMI_FIELDS


def test_summary_temperature_and_throttle_share(tmp_path):
    out = tmp_path / "gpu.csv"
    seq = iter([SMI_OUT_V13, SMI_OUT_V13, SMI_OUT_V13.replace("0x0000000000000004", "0x0000000000000000")
                .replace(", 74,", ", 70,"), SMI_OUT_V13])

    class Mock:
        source = "nvidia-smi"

        def sample(self):
            return gpu.parse_smi(next(seq))

    gpu.run_sampler(out, hz=50, sampler=Mock(), max_samples=4)
    s = gpu.summarize_csv(out, devices=["0"])
    assert s["temp_mean_c"] == pytest.approx(73.0) and s["temp_peak_c"] == 74.0
    assert s["throttle_share"] == {"sw_power_cap": 0.75}  # 3 of 4 samples power-capped
    old = tmp_path / "old.csv"  # a pre-v1.3 file without the columns
    with open(old, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[c for c in gpu.COLUMNS if c not in ("temp_c", "throttle_reasons")])
        w.writeheader()
        w.writerow({"t_ns": 1, "t_unix": "1", "source": "nvml", "device": "0", "gpu_util_pct": "50"})
    so = gpu.summarize_csv(old)
    assert so["temp_mean_c"] is None and so["throttle_share"] is None
