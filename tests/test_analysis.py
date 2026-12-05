"""`llmserve analyze` aggregation and `llmserve figures` (P2-AC8) on synthetic run directories."""

import json
from pathlib import Path

import pytest

from llmserve.analysis import aggregate, capacity, figures, metrics

FIX = Path(__file__).parent / "fixtures" / "run_valid"


def make_run(exp_dir: Path, run_id: str, rate: float, ttft_shift_s: float, platform="mac", model="dev/model",
             series=None):
    """A run dir whose records are a simulated sequential server (service 50 ms) with TTFT shifted by a constant."""
    rd = exp_dir / run_id
    rd.mkdir(parents=True)
    arrivals = [k / rate for k in range(40)]
    recs = capacity.simulate_sequential(arrivals, 0.05, 0.01 + ttft_shift_s, 0.005, 9)
    (rd / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    s = metrics.summarize(recs, n_total=40, slo=metrics.TEXT_SLO, run_id=run_id, exp_id=exp_dir.name)
    (rd / "summary.json").write_text(json.dumps(s))
    meta = json.loads((FIX / "meta.json").read_text())
    meta.update(run_id=run_id, exp_id=exp_dir.name, offered_rps=rate, platform=platform,
                models=[{"id": model, "revision": None, "role": "dev"}],
                config={"backend": {"name": "hf_sequential"}, "series": series})
    (rd / "meta.json").write_text(json.dumps(meta))
    (rd / "quality.json").write_text(json.dumps({"all": {"chrf_pp": 40.0 + ttft_shift_s, "bleu": 10.0}}))
    return rd


@pytest.fixture
def results(tmp_path):
    exp = tmp_path / "results" / "p2-dev"
    for k, shift in enumerate([0.0, 0.2, 0.1]):
        make_run(exp, f"20261110T00000{k}-abcdef1", 2.0, shift)
    make_run(exp, "20261110T000010-abcdef1", 8.0, 0.0)
    (tmp_path / "results" / "traces").mkdir()
    return tmp_path


def test_analyze_run_reproduces_stored_summary(results):
    rd = results / "results" / "p2-dev" / "20261110T000000-abcdef1"
    assert aggregate.analyze_run(rd)["consistent"]
    s = json.loads((rd / "summary.json").read_text())
    s["latency"]["ttft_s"]["p95"] = 0.001  # a hand-edited result must be caught
    (rd / "summary.json").write_text(json.dumps(s))
    a = aggregate.analyze_run(rd)
    assert not a["consistent"] and "ttft_p95_s" in a["diffs"]


def test_aggregate_median_and_min_max(results):
    agg = aggregate.aggregate_experiment(results / "results" / "p2-dev")
    p2, p8 = agg["points"]
    assert p2["offered_rps"] == 2.0 and p2["n_runs"] == 3 and p2["users"] == 20.0
    base = p2["ttft_p50_s"]["min"]
    # TTFT shifted by 0, 0.2, 0.1 s -> median is the 0.1 s run, min/max the 0 and 0.2 s runs
    assert p2["ttft_p50_s"]["median"] == pytest.approx(base + 0.1, abs=1e-6)
    assert p2["ttft_p50_s"]["max"] == pytest.approx(base + 0.2, abs=1e-6)
    assert p2["chrf_pp"]["median"] == pytest.approx(40.1)
    assert p2["verdict"]["n_runs"] == 3 and p8["n_runs"] == 1


def test_figures_write_f2_per_platform_model_group(results):
    out = figures.make_all(results)
    assert [p.name for p in out] == ["F2_latency_mac_dev-model.png"]
    assert out[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and out[0].stat().st_size > 10_000
    idx = json.loads((results / "report" / "figures" / "index.json").read_text())
    assert idx["source"] == "results/ only"


def test_experiments_with_same_series_form_one_curve(tmp_path):
    for k, rate in enumerate([1.0, 2.0, 4.0]):
        make_run(tmp_path / "results" / f"e{k}", f"20261110T00000{k}-abcdef1", rate, 0.0, series="dev-curve")
    make_run(tmp_path / "results" / "other", "20261110T000009-abcdef1", 1.0, 0.0)
    groups = figures.f2_groups(tmp_path / "results")
    (series,) = groups.values()
    by = {a["exp_id"]: a for a in series}
    assert set(by) == {"dev-curve", "other"}
    assert [p["offered_rps"] for p in by["dev-curve"]["points"]] == [1.0, 2.0, 4.0]
    assert by["dev-curve"]["exp_ids"] == ["e0", "e1", "e2"]


def test_saturated_early_stopped_point_is_censored(tmp_path):
    rd = make_run(tmp_path / "results" / "sat", "20261110T000001-abcdef1", 3.0, 0.0)
    s = json.loads((rd / "summary.json").read_text())
    s["early_stopped"] = True
    s["latency"]["ttft_s"]["p95"] = None
    (rd / "summary.json").write_text(json.dumps(s))
    meta = json.loads((rd / "meta.json").read_text())
    meta["config"]["loadgen"] = {"early_stop_ttft_s": 5.0}
    (rd / "meta.json").write_text(json.dumps(meta))
    (p,) = aggregate.aggregate_experiment(tmp_path / "results" / "sat")["points"]
    assert p["all_valid_early_stopped"] and p["early_stop_ttft_s"] == 5.0 and p["ttft_p95_s"]["median"] is None
    assert figures.make_all(tmp_path)  # the censored marker path renders


def test_figures_ignore_a_notebook_mplbackend(results, monkeypatch):
    # Kaggle notebooks export this; the module is absent in our venv (seen in the P2 Kaggle smoke test)
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    assert figures.make_all(results)


def test_figures_skip_microbenchmark_and_profiled_runs(results):
    """`llmserve roofs` run dirs have roofs.json, no summary.json (P3: figures crashed on them); profiled runs are
    never latency points (their meta notes say so), so neither may appear in F2."""
    roofs = results / "results" / "p3-roofs" / "20261110T000020-abcdef1"
    roofs.mkdir(parents=True)
    (roofs / "meta.json").write_text((FIX / "meta.json").read_text())
    (roofs / "roofs.json").write_text("{}")
    rd = make_run(results / "results" / "prof", "20261110T000030-abcdef1", 4.0, 0.0)
    meta = json.loads((rd / "meta.json").read_text())
    meta["config"]["profile"] = {"start_s": 30.0, "duration_s": 3.0}
    (rd / "meta.json").write_text(json.dumps(meta))
    (series,) = figures.f2_groups(results / "results").values()
    assert [a["exp_id"] for a in series] == ["p2-dev"]
    assert figures.make_all(results)


def test_replay_capacity_is_drawn_as_a_separate_replay_series(results):
    """SPEC 7.5 Reporting: figures mark replay-derived points differently from swept ones. A replay.json joins the
    F2 group of its service-time runs' platform and model."""
    svc = make_run(results / "results" / "svc", "20261110T000040-abcdef1", 1.0, 0.0)
    meta = json.loads((svc / "meta.json").read_text())
    meta["offered_rps"] = None  # back_to_back: not a load point
    (svc / "meta.json").write_text(json.dumps(meta))
    rep = {"method": "trace-replay", "label": "trace-replay (calibrated), validated", "outcome": "validated",
           "reportable": True, "inputs": {"service_time_exp": "svc"},
           "capacity": {"capacity_rps": 0.5, "capacity_users": 5.0},
           "per_rate": [{"rate_rps": r, "ttft_p95_s": t, "tpot_p95_s": 0.006, "meets": t <= 1.0}
                        for r, t in ((0.25, 0.08), (0.5, 0.9), (1.0, 3.0))]}
    (results / "results" / "rep").mkdir()
    (results / "results" / "rep" / "replay.json").write_text(json.dumps(rep))
    reps = figures.f2_replays(results / "results")
    (key, (r,)), = reps.items()
    assert key == ("mac", "dev/model") and r["exp_id"] == "rep" and r["capacity_users"] == 5.0
    assert [p["users"] for p in r["points"]] == [2.5, 5.0, 10.0] and r["reportable"]
    out = figures.make_all(results)
    idx = json.loads((results / "report" / "figures" / "index.json").read_text())
    assert idx["replays"] == {"F2_latency_mac_dev-model.png": ["rep"]} and out


def test_series_split_by_gpu_card(tmp_path):
    """Verifier P3 note 5: Kaggle hands out different physical T4s that differ in speed (SPEC 7.2 v1.3), so one F2
    series never mixes cards. The card comes from meta.json (hardware.backend_gpu, v1.3) or, for older Kaggle runs,
    from the committed batch log that lists the run and that batch's env log (nvidia-smi -L UUIDs)."""
    res = tmp_path / "results"
    a = make_run(res / "low", "20261110T000001-abcdef1", 0.05, 0.0, platform="kaggle", model="m", series="s")
    b = make_run(res / "val", "20261110T000002-abcdef2", 0.025, 0.0, platform="kaggle", model="m", series="s")
    meta = json.loads((b / "meta.json").read_text())
    meta["hardware"]["backend_gpu"] = {"index": 0, "uuid": "GPU-5e2fea6d-9a78-e298-5efa-156edfef96cf"}
    (b / "meta.json").write_text(json.dumps(meta))
    logs = res / "kaggle-logs"
    logs.mkdir()
    (logs / "p3a-20261109T184326.log").write_text("run directories:\n  results/low/20261110T000001-abcdef1\n")
    (logs / "p3a-env.txt").write_text("== nvidia-smi -L\n"
                                      "GPU 0: Tesla T4 (UUID: GPU-32471e19-e675-c5be-be21-b674ac656981)\n"
                                      "GPU 1: Tesla T4 (UUID: GPU-ebb2a9d0-6a74-44e1-69fa-392dc9e17f51)\n")
    assert figures.run_card(res, a) == "GPU-32471e19-e675-c5be-be21-b674ac656981"
    assert figures.run_card(res, b) == "GPU-5e2fea6d-9a78-e298-5efa-156edfef96cf"
    (series,) = figures.f2_groups(res).values()
    assert sorted(x["exp_id"] for x in series) == ["s [card GPU-32471e19]", "s [card GPU-5e2fea6d]"]
    # the legend names the experiments a curve holds (P4 verifier note 4: a P4 run was shown as "p3-...")
    assert sorted(x["label"] for x in series) == ["low [card GPU-32471e19]", "val [card GPU-5e2fea6d]"]
    assert figures.make_all(tmp_path)


def test_series_on_one_card_keeps_its_name(tmp_path):
    for k, rate in enumerate([1.0, 2.0]):
        make_run(tmp_path / "results" / f"e{k}", f"20261110T00000{k}-abcdef1", rate, 0.0, series="dev-curve")
    (series,) = figures.f2_groups(tmp_path / "results").values()
    assert [x["exp_id"] for x in series] == ["dev-curve"]  # mac runs, no card info: unchanged
