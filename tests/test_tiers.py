"""SPEC v1.4 (ADR-011): the relaxed text SLO tier, tiered sweeps and the censored strict result.

Relaxed tier (SPEC §5.3): P95 TTFT <= 5.0 s and P95 TPOT <= 100 ms, success >= 99 %. Every run's summary carries a
verdict for both tiers (``slo`` = strict, ``slo_relaxed``). Early stop (SPEC §7.3 v1.4): a relaxed sweep stops at
5 x 5.0 s = 25 s; a run stopped at the strict bound (5 x 1.0 s) has a strict verdict only (``slo_relaxed`` = null).
Censored strict test (SPEC §7.3 v1.4): 3 runs on ``text-r0.05-n70-s1``; if the point fails the strict SLO the strict
capacity is "< 0.05 req/s (< 0.5 users), censored".
"""

import json
import shutil
from pathlib import Path

import pytest

from llmserve import config, schema
from llmserve.analysis import aggregate, capacity, metrics
from llmserve.workload import traces

REPO = Path(__file__).resolve().parents[1]
MS = 1_000_000


def recs_with_ttft(ttfts_s, tpot_s=0.040, n_out=10):
    """Records sent at 1 s spacing whose TTFT values are given; constant TPOT."""
    out = []
    for i, t in enumerate(ttfts_s):
        send = i * 10**9
        first = send + round(t * 1e9)
        chunks = [first + round(k * tpot_s * 1e9) for k in range(n_out)]
        out.append({"i": i, "sample_id": f"s{i}", "t_sched_ns": send, "t_send_ns": send, "t_first_ns": first,
                    "t_last_ns": chunks[-1], "chunk_times_ns": chunks, "n_out": n_out, "finish_reason": "stop",
                    "status": "ok", "error": None, "output_text": "x", "t_asr_ms": None, "warmup": False})
    return out


def summ(ttfts, **kw):
    return metrics.summarize(recs_with_ttft(ttfts, **kw), n_total=len(ttfts), slo=metrics.TEXT_SLO, run_id="r",
                             exp_id="e", n_warmup=0)


# --- summary: both tiers ---------------------------------------------------------------------------------------

def test_relaxed_slo_constants():
    r = metrics.TEXT_RELAXED_SLO
    assert (r.ttft_p95_max_s, r.tpot_p95_max_s, r.min_success_rate) == (5.0, 0.100, 0.99)
    assert metrics.tier_slo("text", "strict") is metrics.TEXT_SLO
    assert metrics.tier_slo("text", "relaxed") is r
    with pytest.raises(ValueError):
        metrics.tier_slo("speech", "relaxed")  # speech keeps only the speech SLO (SPEC 5.3)


def test_summary_has_both_verdicts():
    s = summ([3.0] * 20)  # P95 TTFT 3 s: fails strict (1 s), meets relaxed (5 s)
    assert s["slo"]["meets"] is False
    rel = s["slo_relaxed"]
    assert rel["name"] == "text_relaxed" and rel["ttft_p95_max_s"] == 5.0 and rel["tpot_p95_max_s"] == 0.1
    assert rel["ttft_p95_s"] == pytest.approx(3.0) and rel["meets"] is True
    schema.validate_summary(s)
    # goodput stays strict (the headline tier)
    assert s["goodput_rps"] == 0.0
    # TPOT 120 ms fails both tiers
    s2 = summ([0.5] * 20, tpot_s=0.120)
    assert s2["slo"]["meets"] is False and s2["slo_relaxed"]["meets"] is False


def test_speech_summary_has_no_relaxed_tier():
    s = metrics.summarize(recs_with_ttft([0.5] * 5), n_total=5, slo=metrics.SPEECH_SLO, run_id="r", exp_id="e",
                          n_warmup=0)
    assert s["slo_relaxed"] is None
    schema.validate_summary(s)


def test_pre_v14_summary_still_validates():
    s = summ([0.5] * 20)
    del s["slo_relaxed"]
    schema.validate_summary(s)


@pytest.mark.parametrize("bound, relaxed", [(5.0, None), (25.0, False), (None, None)])
def test_early_stop_tier_rule(bound, relaxed):
    s = summ([0.5] * 20)
    assert s["slo"]["meets"] and s["slo_relaxed"]["meets"]
    metrics.apply_early_stop(s, bound)
    assert s["early_stopped"] is True and s["slo"]["meets"] is False
    if relaxed is None:  # stopped at the strict bound (or unknown): strict verdict only
        assert s["slo_relaxed"] is None
    else:
        assert s["slo_relaxed"]["meets"] is False
    schema.validate_summary(s)


# --- point verdicts per tier -----------------------------------------------------------------------------------

def test_point_verdict_per_tier_and_early_stop_fails():
    a, b, c = summ([3.0] * 20), summ([3.2] * 20), summ([2.8] * 20)
    assert capacity.point_verdict([a, b, c], metrics.TEXT_SLO)["meets"] is False
    v = capacity.point_verdict([a, b, c], metrics.TEXT_RELAXED_SLO, tier_key="slo_relaxed")
    assert v["meets"] is True and v["ttft_p95_s"] == pytest.approx(3.0)
    # an early-stopped run fails its tier even if its completed requests look fine
    d = summ([0.5] * 20)
    metrics.apply_early_stop(d, 25.0)
    assert capacity.point_verdict([d], metrics.TEXT_RELAXED_SLO, tier_key="slo_relaxed")["meets"] is False
    # a run with no verdict for the tier (stopped at the strict bound) makes the point "not judged"
    e = summ([0.5] * 20)
    metrics.apply_early_stop(e, 5.0)
    assert capacity.point_verdict([a, e], metrics.TEXT_RELAXED_SLO, tier_key="slo_relaxed")["meets"] is None


def test_relaxed_capacity_search_on_a_simulated_server():
    """Sequential server, S = 1 s (prefill 0.1 s): the relaxed capacity is well above the strict one, and the events
    record the tier's verdict."""
    manifest = [{"sample_id": f"test-{k:06d}"} for k in range(265)]

    def probe(rate, rep):
        _, rows = traces.make_trace(manifest, "ab" * 32, "text", rate, 265, 1)
        recs = capacity.simulate_sequential([r["t_offset_s"] for r in rows], 1.0, 0.1, 0.05, 19)
        return metrics.summarize(recs, n_total=265, slo=metrics.TEXT_SLO, run_id=f"r{rate}", exp_id="e")

    strict = capacity.capacity_search(probe, start_rps=0.05, slo=metrics.TEXT_SLO)
    relaxed = capacity.capacity_search(probe, start_rps=0.05, slo=metrics.TEXT_RELAXED_SLO,
                                       tier_key="slo_relaxed")
    assert relaxed["tier"] == "relaxed" and strict["tier"] == "strict"
    assert relaxed["capacity_rps"] > 1.5 * strict["capacity_rps"]
    ev = relaxed["events"][0]
    assert {"meets", "meets_strict", "meets_relaxed"} <= set(ev)


# --- censored strict test --------------------------------------------------------------------------------------

def _named(s, rid):
    return {**s, "run_id": rid}


def test_censored_strict_result_when_median_ttft_exceeds_bound():
    runs = [_named(summ([t] * 50), f"r{k}") for k, t in enumerate([1.8, 0.9, 2.0])]
    r = capacity.censored_strict_result(runs, rate_rps=0.05)
    assert r["tier"] == "strict" and r["censored"] is True
    assert r["capacity_rps"] is None and r["upper_bound_rps"] == 0.05 and r["upper_bound_users"] == 0.5
    assert r["label"] == "< 0.05 req/s (< 0.5 users), censored"
    assert r["median_ttft_p95_s"] == pytest.approx(1.8)
    assert [v["ttft_p95_s"] for v in r["runs"]] == pytest.approx([1.8, 0.9, 2.0])  # all 3 values reported
    assert r["run_ids"] == ["r0", "r1", "r2"]


def test_censored_strict_result_when_the_point_meets_the_slo():
    runs = [_named(summ([t] * 50), f"r{k}") for k, t in enumerate([0.8, 0.9, 1.2])]
    r = capacity.censored_strict_result(runs, rate_rps=0.05)
    assert r["censored"] is False and r["meets"] is True
    assert "strict sweep" in r["action"]


def test_censored_strict_needs_three_valid_runs():
    with pytest.raises(ValueError):
        capacity.censored_strict_result([_named(summ([2.0] * 50), "r0")], rate_rps=0.05)


# --- config ----------------------------------------------------------------------------------------------------

def _exp_yaml(tmp_path, body):
    root = tmp_path
    (root / "pyproject.toml").write_text("")
    for sub in ("configs/models", "configs/backends"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy(REPO / "configs/prompt.yaml", root / "configs/prompt.yaml")
    shutil.copy(REPO / "configs/models/fake.yaml", root / "configs/models/fake.yaml")
    shutil.copy(REPO / "configs/backends/fake.yaml", root / "configs/backends/fake.yaml")
    p = root / "e.yaml"
    p.write_text("""exp_id: e
phase: 4
backend: configs/backends/fake.yaml
model: configs/models/fake.yaml
workload:
  mode: text
""" + body)
    return p


def test_sweep_tier_config(tmp_path):
    p = _exp_yaml(tmp_path, "  trace: results/traces/x.jsonl\nslo: text\nsweep:\n  start_rps: 0.4\n  n_requests: 265\n"
                            "  seed: 1\n  tier: relaxed\n")
    e = config.load_experiment(p)
    assert e.sweep.tier == "relaxed"
    assert config.load_experiment(_exp_yaml(tmp_path, "  trace: results/traces/x.jsonl\nslo: text\nsweep:\n"
                                            "  start_rps: 0.4\n  n_requests: 265\n  seed: 1\n")).sweep.tier == "strict"


def test_relaxed_tier_needs_text_slo(tmp_path):
    p = _exp_yaml(tmp_path, "  trace: results/traces/x.jsonl\nslo: speech\nsweep:\n  start_rps: 0.4\n"
                            "  n_requests: 265\n  seed: 1\n  tier: relaxed\n")
    with pytest.raises(config.ConfigError):
        config.load_experiment(p)


def test_censored_strict_config_rules(tmp_path):
    ok = "  trace: results/traces/text-r0.05-n70-s1-ec374b59.jsonl\nslo: text\ncensored_strict: true\n"
    assert config.load_experiment(_exp_yaml(tmp_path, ok)).censored_strict is True
    bad_trace = "  trace: results/traces/text-r0.1-n70-s1-ec374b59.jsonl\nslo: text\ncensored_strict: true\n"
    with pytest.raises(config.ConfigError, match="text-r0.05-n70-s1"):
        config.load_experiment(_exp_yaml(tmp_path, bad_trace))
    with_sweep = ok + "sweep:\n  start_rps: 0.4\n  n_requests: 265\n  seed: 1\n"
    with pytest.raises(config.ConfigError):
        config.load_experiment(_exp_yaml(tmp_path, with_sweep))


# --- aggregate: relaxed verdict, backfilled for pre-v1.4 runs ---------------------------------------------------

def test_aggregate_backfills_relaxed_verdict(tmp_path):
    from tests.test_analysis import make_run

    exp = tmp_path / "results" / "x"
    for k in range(3):
        rd = make_run(exp, f"20261110T00000{k}-abcdef1", 2.0, 2.0)  # TTFT shifted by 2 s: strict fail, relaxed ok
        s = json.loads((rd / "summary.json").read_text())
        s.pop("slo_relaxed", None)  # a pre-v1.4 run
        (rd / "summary.json").write_text(json.dumps(s))
    before = {p: p.read_bytes() for p in exp.rglob("summary.json")}
    agg = aggregate.aggregate_experiment(exp)
    (pt,) = agg["points"]
    assert pt["verdict"]["meets"] is False
    assert pt["verdict_relaxed"]["meets"] is True and pt["relaxed_backfilled"] is True
    assert {p: p.read_bytes() for p in exp.rglob("summary.json")} == before  # measured files untouched
    a = aggregate.analyze_run(exp / "20261110T000000-abcdef1")
    assert a["consistent"] and a["summary"]["slo_relaxed"]["meets"] is True


def test_run_censored_strict_writes_sweep_json(tmp_path, monkeypatch):
    """`llmserve sweep` on a censored_strict experiment: runs the repeats (stubbed here; a real run takes ~23 min at
    0.05 req/s), then writes sweep.json with tier strict and the censored verdict over the valid runs."""
    from llmserve import runner

    p = _exp_yaml(tmp_path, "  trace: results/traces/text-r0.05-n70-s1-ec374b59.jsonl\nslo: text\n"
                            "censored_strict: true\n")
    tdir = tmp_path / "results" / "traces"
    tdir.mkdir(parents=True)
    shutil.copy(REPO / "results/traces/text-r0.05-n70-s1-ec374b59.jsonl", tdir)
    exp = config.load_experiment(p)
    rds = []
    for k, t in enumerate([1.9, 2.1, 0.7, 1.7]):
        rd = tmp_path / "results" / "e" / f"r{k}"
        rd.mkdir(parents=True)
        s = {**summ([t] * 50), "run_id": f"r{k}"}
        s["send_lag_ms"]["valid"] = k != 2  # run 2 is invalid (send lag): left out
        (rd / "summary.json").write_text(json.dumps(s))
        rds.append((rd, s["send_lag_ms"]["valid"]))
    calls = []
    monkeypatch.setattr(runner, "run_experiment", lambda e, **kw: calls.append(kw) or [])
    monkeypatch.setattr(runner, "existing_runs", lambda e, trace_id: rds)
    out = json.loads(runner.run_censored_strict(exp, log=lambda s: None).read_text())
    assert calls and calls[0]["top_up"] is True
    assert out["tier"] == "strict" and out["censored"] is True and out["run_ids"] == ["r0", "r1", "r3"]
    assert out["median_ttft_p95_s"] == pytest.approx(1.9) and out["trace_id"].startswith("text-r0.05-n70-s1-")
    assert out["label"] == "< 0.05 req/s (< 0.5 users), censored"
