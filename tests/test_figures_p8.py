"""P8-AC1 figures: F6 (HTA temporal breakdown, baseline vs best; SPEC 8.2, 9.3) and Fq (quality per configuration,
with the SPEC 5.4 output-length guard against the P3 reference)."""

import json

import pytest

from llmserve.analysis import figure_specs, figures

CARD = "GPU-00e9fc92-376e-645e-72ef-d8c6e3ada77f"
TEMPORAL_HDR = ("rank,idle_time(us),compute_time(us),non_compute_time(us),kernel_time(us),idle_time_pctg,"
                "compute_time_pctg,non_compute_time_pctg\n")


def profiled_run(res, exp, run_id, idle, compute, non_compute, rate=1.0):
    rd = res / exp / run_id
    (rd / "hta").mkdir(parents=True)
    (rd / "hta" / "temporal_breakdown.csv").write_text(
        TEMPORAL_HDR + f"0,{idle * 1e4},{compute * 1e4},{non_compute * 1e4},1e6,{idle},{compute},{non_compute}\n")
    (rd / "meta.json").write_text(json.dumps({"run_id": run_id, "offered_rps": rate, "trace_id": "t",
                                              "hardware": {"backend_gpu": {"index": 0, "uuid": CARD}}}))
    return rd


def svc_run(res, exp, run_id, chrf, bleu, n_out_mean, cap_rate, wer=None, n=265):
    rd = res / exp / run_id
    rd.mkdir(parents=True)
    q = {"measured": {"n": n, "chrf_pp": chrf, "bleu": bleu}, "wer": wer}
    if wer is not None:
        q["wer_measured"] = wer + 0.001
    (rd / "quality.json").write_text(json.dumps(q))
    (rd / "summary.json").write_text(json.dumps({"output_len": {"mean": n_out_mean, "p50": 64, "p95": 116},
                                                 "cap_hit": {"rate": cap_rate, "rule": "finish_reason"}}))
    (rd / "meta.json").write_text(json.dumps({"run_id": run_id, "hardware": {"backend_gpu": {"uuid": CARD}}}))
    return rd


def test_f6_table_takes_the_median_over_runs_with_the_range(tmp_path):
    res = tmp_path / "results"
    for k, (idle, comp) in enumerate([(59.48, 40.52), (58.44, 41.56), (59.19, 40.81)]):
        profiled_run(res, "p3-baseline-profile", f"20261109T20475{k}-9bc91b5", idle, comp, 0.0)
    profiled_run(res, "p5c-fp16pc-chk-profile", "20261111T124339-3ccaac2", 20.55, 79.37, 0.08, rate=8.0)
    spec = [{"name": "baseline", "exp": "p3-baseline-profile"}, {"name": "best", "exp": "p5c-fp16pc-chk-profile"},
            {"name": "absent", "exp": "p9-missing"}]
    t = figures.f6_table(res, spec)
    assert [r["name"] for r in t["rows"]] == ["baseline", "best"]  # missing experiments are skipped
    b = t["rows"][0]
    assert b["n_runs"] == 3 and b["offered_rps"] == 1.0 and b["card"] == CARD
    assert b["idle_pct"] == pytest.approx(59.19) and b["compute_pct"] == pytest.approx(40.81)
    assert b["idle_range"] == pytest.approx((58.44, 59.48))
    assert t["rows"][1]["non_compute_pct"] == pytest.approx(0.08)
    assert t["rows"][1]["offered_rps"] == 8.0


def test_f6_spec_starts_at_the_baseline_and_ends_at_the_best_configuration():
    exps = [r["exp"] for r in figure_specs.F6]
    assert exps[0] == "p3-baseline-profile" and exps[-1] == "p5c-fp16pc-chk-profile"


def test_fq_table_reports_quality_and_the_output_length_guard(tmp_path):
    res = tmp_path / "results"
    for k in range(3):
        svc_run(res, "p3-baseline-svc", f"20261109T18465{k}-9bc91b5", 42.92, 18.20, 69.0, 0.0)
        svc_run(res, "p5b-int4pc-svc", f"20261111T05464{k}-ea2dccd", 41.43 + 0.01 * k, 17.07, 67.5, 0.0)
        svc_run(res, "p6b-speech-svc", f"20261112T05574{k}-97e1f31", 41.20, 15.06, 69.7, 0.0038, wer=0.0582)
        svc_run(res, "p9-loopy-svc", f"20261112T05575{k}-97e1f31", 30.0, 9.0, 80.0, 0.05)
    spec = [{"name": "ref", "exp": "p3-baseline-svc", "model": "LLM-S"},
            {"name": "int4", "exp": "p5b-int4pc-svc", "model": "LLM-S"},
            {"name": "speech", "exp": "p6b-speech-svc", "model": "LLM-S"},
            {"name": "loopy", "exp": "p9-loopy-svc", "model": "LLM-S"},
            {"name": "absent", "exp": "p9-missing", "model": "LLM-S"}]
    t = figures.fq_table(res, spec, ref_exp="p3-baseline-svc")
    rows = {r["name"]: r for r in t["rows"]}
    assert set(rows) == {"ref", "int4", "speech", "loopy"}
    i4 = rows["int4"]
    assert i4["n_runs"] == 3 and i4["n_measured"] == 265
    assert i4["chrf"] == pytest.approx(41.44) and i4["chrf_range"] == pytest.approx((41.43, 41.45))
    assert i4["d_chrf"] == pytest.approx(41.44 - 42.92)
    assert i4["guard_tripped"] is False  # n_out −2.2 %, cap-hit +0 pp
    assert rows["speech"]["wer"] == pytest.approx(0.0592)  # wer_measured (the 265 measured requests) preferred
    assert rows["ref"]["wer"] is None
    lo = rows["loopy"]  # cap-hit +5 pp and n_out +15.9 %: SPEC 5.4 threshold exceeded
    assert lo["guard_tripped"] is True
    assert lo["d_cap_hit_pp"] == pytest.approx(5.0) and lo["d_n_out_rel"] == pytest.approx(80 / 69 - 1)


def test_make_all_writes_f6_and_fq_when_their_experiments_exist(tmp_path, monkeypatch):
    res = tmp_path / "results"
    profiled_run(res, "p3-baseline-profile", "20261109T204759-9bc91b5", 59.48, 40.52, 0.0)
    profiled_run(res, "p5c-fp16pc-chk-profile", "20261111T124339-3ccaac2", 20.55, 79.37, 0.08, rate=8.0)
    svc_run(res, "p3-baseline-svc", "20261109T184653-9bc91b5", 42.92, 18.20, 69.0, 0.0)
    monkeypatch.setattr(figure_specs, "F6", [{"name": "baseline", "exp": "p3-baseline-profile"},
                                             {"name": "best", "exp": "p5c-fp16pc-chk-profile"}])
    monkeypatch.setattr(figure_specs, "FQ", [{"name": "ref", "exp": "p3-baseline-svc", "model": "LLM-S"}])
    monkeypatch.setattr(figures, "hol_runs", lambda results: [])
    for f in ("f2_groups", "f2_replays", "f3_groups"):  # the minimal fixture runs are not latency points
        monkeypatch.setattr(figures, f, lambda results: {})
    written = {p.name for p in figures.make_all(tmp_path)}
    assert {"F6_hta_temporal.png", "Fq_quality.png"} <= written
    idx = json.loads((tmp_path / "report" / "figures" / "index.json").read_text())
    assert idx["f6"]["rows"][0]["exp"] == "p3-baseline-profile"
    assert idx["fq"]["rows"][0]["chrf"] == pytest.approx(42.92)
