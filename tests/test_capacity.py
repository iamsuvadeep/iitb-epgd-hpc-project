"""Capacity search (P2-AC5, SPEC §7.3) and its analytic reference.

## Expected capacity of the fake backend, derived

Fake backend used for AC5 (``configs/backends/fake_sweep.yaml``): prefill_ms = 20, per_token_ms = 5,
output_tokens = 17. One request at a time, so the service time is deterministic:

    D = prefill + (k − 1) · per_token = 20 + 16 · 5 = 100 ms     →  saturation rate μ = 1/D = 10 req/s

Poisson arrivals + one FIFO server + deterministic service = the **M/D/1 queue**. For a request that waits W in the
queue, TTFT = W + prefill (the first token leaves 20 ms after service starts) and TPOT = 5 ms (always meets 100 ms).
So the text SLO (P95 TTFT ≤ 1.0 s) holds while the 95th percentile of W is ≤ 0.98 s.

The stationary waiting-time distribution of M/D/1 (Erlang's formula, ``capacity.md1_wait_cdf``) gives
P95(W) = 0.98 s at **λ* = 8.59 req/s (ρ = 0.86), i.e. 85.9 users** (N = 10 s · λ). That is the expected capacity.

Why not simply μ = 10 req/s? Queueing: as ρ → 1 the waiting time explodes (mean W = ρD / (2(1 − ρ)), the
Pollaczek–Khinchine formula). A latency SLO caps utilisation below 1.

What a *finite* sweep measures: each probe replays 200 requests starting from an empty queue, so the tail has less
time to build than in steady state. The measured capacity is therefore biased **upward**. A discrete-event simulation
of the same traces (no wall clock) finds 9–10 req/s for seeds 1–5 (ratio 1.05–1.16), inside the ±20 % that AC5
allows. The real-server sweep (marker ``slow``) is expected to land in the same place.
"""

import math
import random

import numpy as np
import pytest

from llmserve.analysis import capacity, metrics
from llmserve.workload import traces

D, PREFILL, PER_TOKEN, K = 0.100, 0.020, 0.005, 17
MANIFEST = [{"sample_id": f"test-{k:06d}"} for k in range(265)]


@pytest.fixture(scope="module")
def lam_star():
    return capacity.md1_slo_capacity(D, PREFILL, ttft_bound_s=1.0)


def test_expected_capacity_value(lam_star):
    assert lam_star == pytest.approx(8.5945, abs=0.001)
    assert 10 * lam_star == pytest.approx(85.9, abs=0.05)  # users


def lindley(lam, d, n, seed):
    """Waiting times of a long M/D/1 simulation (Lindley recursion)."""
    rng = np.random.default_rng(seed)
    gaps = rng.exponential(1 / lam, n)
    w = np.empty(n)
    w[0] = 0.0
    for i in range(1, n):
        w[i] = max(0.0, w[i - 1] + d - gaps[i])
    return w[1000:]


@pytest.mark.parametrize("lam", [5.0, 8.0])
def test_md1_formula_matches_simulation_and_pollaczek_khinchine(lam):
    w = lindley(lam, D, 1_000_000, seed=1)
    rho = lam * D
    assert w.mean() == pytest.approx(rho * D / (2 * (1 - rho)), rel=0.05)  # P-K mean
    q95 = capacity.md1_wait_quantile(0.95, lam, D)
    assert np.percentile(w, 95) == pytest.approx(q95, rel=0.07)  # strongly autocorrelated at rho = 0.8
    assert capacity.md1_wait_cdf(0.0, lam, D) == pytest.approx(1 - rho)  # P(no wait) = 1 - rho


def summary_of(recs, n):
    return metrics.summarize(recs, n_total=n, slo=metrics.TEXT_SLO, run_id="r", exp_id="e")


def sim_probe(n, seed):
    def probe(rate, rep):
        _, rows = traces.make_trace(MANIFEST, "ab" * 32, "text", rate, n, seed)
        recs = capacity.simulate_sequential([r["t_offset_s"] for r in rows], D, PREFILL, PER_TOKEN, K)
        return summary_of(recs, n)

    return probe


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_search_on_simulated_fake_backend_recovers_capacity(lam_star, seed):
    res = capacity.capacity_search(sim_probe(200, seed), start_rps=2.0, slo=metrics.TEXT_SLO)
    assert res["capacity_rps"] == pytest.approx(lam_star, rel=0.20)
    lo, hi = res["bracket_rps"]
    assert lo < hi and (hi - lo) / 2 <= 0.10 * ((lo + hi) / 2) + 1e-9 or len(
        [e for e in res["events"] if e["phase"] == "bisect"]) == 3


def threshold_probe(cap, calls, flaky=None):
    """Synthetic probe: passes iff rate <= cap (optionally overridden per (rate, repeat))."""

    def probe(rate, rep):
        calls.append((rate, rep))
        ok = rate <= cap
        if flaky and (rate, rep) in flaky:
            ok = flaky[(rate, rep)]
        p95 = 0.5 if ok else 3.0
        return {"run_id": f"r{len(calls)}", "success_rate": 1.0, "send_lag_ms": {"valid": True},
                "latency": {"ttft_s": {"p95": p95}, "tpot_s": {"p95": 0.02}},
                "slo": {"meets": ok}}

    return probe


def test_doubling_bisection_and_confirmation_counts():
    calls = []
    res = capacity.capacity_search(threshold_probe(7.3, calls), start_rps=1.0, slo=metrics.TEXT_SLO)
    # doubling 1, 2, 4, 8 (fail) -> [4, 8]; bisect 6 pass -> [6, 8]; 7 pass -> [7, 8]; then the half-width
    # 0.5 is within 10 % of the midpoint 7.5, so bisection stops after 2 steps
    assert res["bracket_rps"] == [7.0, 8.0] and res["capacity_users"] == 70.0
    phases = [e["phase"] for e in res["events"]]
    assert phases.count("bisect") == 2
    per_rate = {p["rate_rps"]: p["n_runs"] for p in res["points"]}
    assert per_rate[7.0] == 3 and per_rate[8.0] == 3  # bracketing points: 3 repeats (SPEC 7.1 exception)
    assert all(n == 1 for r, n in per_rate.items() if r not in (7.0, 8.0))  # probe points: 1 run


def test_start_that_fails_is_halved():
    calls = []
    res = capacity.capacity_search(threshold_probe(0.3, calls), start_rps=1.0, slo=metrics.TEXT_SLO)
    assert res["capacity_rps"] is not None and res["capacity_rps"] <= 0.3 < res["bracket_rps"][1]


def test_confirmation_flip_moves_bracket_down():
    calls = []
    # 7.0 passes once as a probe but fails both confirmation repeats -> median verdict FAIL -> bracket [6, 7]
    flaky = {(7.0, 1): False, (7.0, 2): False}
    res = capacity.capacity_search(threshold_probe(7.3, calls, flaky), start_rps=1.0, slo=metrics.TEXT_SLO)
    assert res["bracket_rps"] == [6.0, 7.0]
    pts = {p["rate_rps"]: p for p in res["points"]}
    assert pts[6.0]["n_runs"] == 3 and pts[6.0]["meets"] and not pts[7.0]["meets"]


def test_confirmation_flip_of_the_lowest_probed_point_halves_further():
    """P6 (p6b-speech-sweep-dyn8): the start halving passed first at 0.25, both confirmation repeats failed, and no
    passing point was probed below it. The search must go on downward (halve, bisect, confirm) instead of stopping
    with an open bracket [None, 0.25]."""
    calls = []
    flaky = {(0.25, 1): False, (0.25, 2): False}
    res = capacity.capacity_search(threshold_probe(0.26, calls, flaky), start_rps=2.0, slo=metrics.TEXT_SLO)
    # 2, 1, 0.5 fail, 0.25 passes; bisect 0.375 fails, 0.3125 fails, 0.2812 fails; confirm 0.25 -> FAIL (2 of 3);
    # halve to 0.125 (pass) -> bracket [0.125, 0.25]; bisect 0.1875 pass, 0.2188 pass; confirm 0.2188 (pass) x3
    assert res["bracket_rps"] == [0.2188, 0.25] and res["note"] is None
    pts = {p["rate_rps"]: p for p in res["points"]}
    assert pts[0.2188]["n_runs"] == 3 and pts[0.2188]["meets"]
    assert pts[0.25]["n_runs"] == 3 and not pts[0.25]["meets"]
    assert 0.125 in pts and pts[0.125]["n_runs"] == 1


def test_confirmation_flip_with_no_passing_rate_below_reports_open_bracket():
    calls = []
    # 0.25 passes once, then nothing passes anywhere below: after max_halvings the result is [None, lowest failed]
    flaky = {(0.25, 0): True}
    res = capacity.capacity_search(threshold_probe(0.0, calls, flaky), start_rps=2.0, slo=metrics.TEXT_SLO,
                                   max_halvings=6)
    assert res["capacity_rps"] is None and res["note"].startswith("bracket lower point failed on confirmation")
    assert res["bracket_rps"][1] < 0.25


def test_invalid_send_lag_is_rerun():
    calls = []
    base = threshold_probe(3.0, calls)
    bad = {"n": 0}

    def probe(rate, rep):
        s = base(rate, rep)
        if rate == 2.0 and bad["n"] == 0:
            bad["n"] += 1
            s["send_lag_ms"] = {"valid": False}
        return s

    res = capacity.capacity_search(probe, start_rps=1.0, slo=metrics.TEXT_SLO)
    ev = [e for e in res["events"] if e["rate_rps"] == 2.0]
    assert [e["send_lag_valid"] for e in ev][:2] == [False, True]
    assert {p["rate_rps"]: p["n_runs"] for p in res["points"]}[2.0] >= 1


def test_point_verdict_uses_medians():
    def s(p95, succ=1.0):
        return {"success_rate": succ, "latency": {"ttft_s": {"p95": p95}, "tpot_s": {"p95": 0.05}}}

    v = capacity.point_verdict([s(0.9), s(1.2), s(0.95)], metrics.TEXT_SLO)
    assert v["meets"] and v["ttft_p95_s"] == 0.95
    v = capacity.point_verdict([s(0.9), s(None), s(None)], metrics.TEXT_SLO)  # no successful request
    assert not v["meets"] and v["ttft_p95_s"] is None


def test_round_rate_avoids_float_noise():
    assert capacity._round_rate((7.0 + 7.5) / 2) == 7.25
    assert capacity._round_rate(1 / 3) == 0.3333
    random.seed(0)
    assert all(math.isfinite(capacity._round_rate(random.random() * 100)) for _ in range(10))
