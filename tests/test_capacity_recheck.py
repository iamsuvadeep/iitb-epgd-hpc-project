"""P6-AC0(c) (spec v1.6): re-check a known capacity bracket, and continue the SPEC 7.3 search when it moves; one set of
runs judged for both tiers (a run that completes counts for both, SPEC 7.3 v1.4)."""

import pytest

from llmserve.analysis import capacity, metrics


def threshold_probe(cap_rps, calls):
    """A probe whose run passes both tiers iff rate <= cap_rps (TPOT-bound, like the P5 vLLM sweeps)."""

    def probe(rate, rep):
        calls.append(rate)
        ok = rate <= cap_rps
        return {"run_id": f"r{len(calls)}", "send_lag_ms": {"valid": True}, "success_rate": 1.0,
                "latency": {"ttft_s": {"p95": 0.2}, "tpot_s": {"p95": 0.05 if ok else 0.15}},
                "slo": {"meets": ok}, "slo_relaxed": {"meets": ok}, "early_stopped": False}

    return probe


def test_bracket_holds():
    calls = []
    res = capacity.capacity_search(threshold_probe(5.5, calls), start_rps=1.0, slo=metrics.TEXT_SLO,
                                   initial_bracket=(5.0, 6.0))
    assert res["capacity_rps"] == 5.0 and res["bracket_rps"] == [5.0, 6.0]
    assert sorted(calls) == [5.0] * 3 + [6.0] * 3  # only the bracket points, 3 runs each
    assert {e["phase"] for e in res["events"]} == {"recheck"}
    assert res["recheck"] == {"initial_bracket_rps": [5.0, 6.0], "outcome": "bracket held"}


def test_lower_point_fails_search_continues_downward():
    calls = []
    res = capacity.capacity_search(threshold_probe(4.2, calls), start_rps=1.0, slo=metrics.TEXT_SLO,
                                   initial_bracket=(5.0, 6.0))
    # halve from 5 -> 2.5 passes; bisect 3.75 pass, 4.375 fail (half-width 0.31 <= 10 % of 4.06): stop; confirm
    assert res["capacity_rps"] == 3.75 and res["bracket_rps"] == [3.75, 4.375]
    assert calls.count(3.75) == 3 and calls.count(4.375) == 3 and calls.count(2.5) == 1
    assert res["recheck"]["outcome"] == "lower point failed: searched downward"


def test_upper_point_passes_search_continues_upward():
    calls = []
    res = capacity.capacity_search(threshold_probe(13.0, calls), start_rps=1.0, slo=metrics.TEXT_SLO,
                                   initial_bracket=(10.0, 12.0))
    # double from 12 -> 24 fails; bisect 18 fail, 15 fail, 13.5 fail (3 steps); bracket [12, 13.5]
    assert res["capacity_rps"] == 12.0 and res["bracket_rps"] == [12.0, 13.5]
    assert calls.count(13.5) == 3 and calls.count(12.0) == 3
    assert res["recheck"]["outcome"] == "upper point passed: searched upward"


def test_second_tier_reuses_runs():
    """The relaxed search starts from the strict result and reuses every run it already has (cached probe)."""
    calls = []
    base = threshold_probe(5.5, calls)
    cache: dict = {}
    strict = capacity.capacity_search(capacity.cached_probe(base, cache), start_rps=1.0,
                                      slo=metrics.TEXT_SLO, initial_bracket=(5.0, 6.0))
    n_strict = len(calls)
    relaxed = capacity.capacity_search(capacity.cached_probe(base, cache, tier_key="slo_relaxed"), start_rps=1.0,
                                       slo=metrics.RELAXED_SLOS["text"], tier_key="slo_relaxed",
                                       initial_bracket=tuple(strict["bracket_rps"]))
    assert len(calls) == n_strict  # no new runs: the relaxed verdicts agree
    assert relaxed["capacity_rps"] == 5.0 and relaxed["tier"] == "relaxed"


def test_cached_probe_skips_runs_without_a_verdict_for_the_tier():
    """A run early-stopped at the strict bound has no relaxed verdict (SPEC 7.3 v1.4): the relaxed search runs anew."""
    calls = []
    cache = {6.0: [{"run_id": "x", "slo_relaxed": None}]}

    def probe(rate, rep):
        calls.append((rate, rep))
        return {"run_id": "new", "slo_relaxed": {"meets": False}}

    p = capacity.cached_probe(probe, cache, tier_key="slo_relaxed")
    assert p(6.0, 0)["run_id"] == "new" and calls == [(6.0, 0)]


def test_initial_bracket_needs_lo_below_hi():
    with pytest.raises(ValueError):
        capacity.capacity_search(threshold_probe(5, []), start_rps=1.0, slo=metrics.TEXT_SLO,
                                 initial_bracket=(6.0, 5.0))


def test_max_rps_caps_doubling_and_reports_an_open_bracket():
    """Speech traces have n <= 265 (SPEC 4.1), so a 60 s sweep point exists only up to ~3.97 req/s: doubling is clamped
    to max_rps, and if the SLO still holds there the result is an open upper bracket, never a probe above it."""
    calls = []
    res = capacity.capacity_search(threshold_probe(10.0, calls), start_rps=1.0, slo=metrics.TEXT_SLO, max_rps=3.96)
    assert max(calls) == 3.96 and res["capacity_rps"] == 3.96 and res["bracket_rps"] == [3.96, None]
    assert "max_rps" in res["note"]
    calls = []
    res = capacity.capacity_search(threshold_probe(3.0, calls), start_rps=1.0, slo=metrics.TEXT_SLO, max_rps=3.96)
    assert max(calls) == 3.96 and res["capacity_rps"] < 3.96 and res["bracket_rps"][1] is not None
