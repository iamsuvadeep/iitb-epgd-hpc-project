"""Capacity search (SPEC §5.3, §7.3) and the M/D/1 reference used to test it.

**Search** (``capacity_search``): the probe function runs one experiment at arrival rate λ and returns its verdict.
1. Probe λ = start. If it fails, halve until a point passes (the protocol assumes a passing start; this guards it).
2. **Doubling:** double λ until the SLO fails, giving a bracket [lo = last pass, hi = first fail].
3. **Bisection:** probe the midpoint, at most ``max_bisect`` times, stopping once the bracket's half-width is within
   ``rel_tol`` of its midpoint (±10 %).
4. **Confirmation:** probe points get 1 run each; the two bracketing points get ``repeats`` (≥ 3) runs in total. A
   point's verdict is the SLO verdict of the *medians* over its repeats (median success rate, median P95 TTFT, median
   P95 TPOT). If confirmation flips a verdict, the bracket moves to the neighbouring probed point and is confirmed again
   (bounded).
5. Capacity = the confirmed lo, in req/s and in users (N = 10 s × λ, SPEC §5.3), with the bracket.

Runs whose P99 send lag exceeds 10 ms are invalid (SPEC §7.1) and are re-run (up to ``max_invalid_retries``).

**M/D/1 reference** (``md1_wait_cdf``): a sequential server with deterministic service time D under Poisson arrivals
is the M/D/1 queue. Its stationary waiting-time distribution (Erlang, 1909; see e.g. Gross & Harris, *Fundamentals of
Queueing Theory*) is, for t ≥ 0 and ρ = λD < 1:

    P(W ≤ t) = (1 − ρ) · Σ_{k=0}^{⌊t/D⌋} [λ(kD − t)]^k / k! · e^{−λ(kD − t)}

The terms alternate in sign and grow large, so it is evaluated with 80-digit decimals. For the fake backend, the first
token leaves the server ``prefill`` after the request starts, so TTFT = W + prefill and TPOT = per_token exactly. The
SLO capacity is the λ* at which the 95th percentile of W equals 1.0 s − prefill.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from decimal import Decimal, getcontext

from llmserve.analysis import metrics

# --- M/D/1 reference -----------------------------------------------------------------------------------------


def md1_wait_cdf(t: float, lam: float, d: float) -> float:
    """P(W <= t) for the stationary M/D/1 queue (FCFS), arrival rate lam, service time d."""
    if lam * d >= 1:
        return 0.0
    if t < 0:
        return 0.0
    getcontext().prec = 80
    T, L, D = Decimal(repr(t)), Decimal(repr(lam)), Decimal(repr(d))
    s = Decimal(0)
    for k in range(int(T / D) + 1):
        x = L * (k * D - T)
        s += (x**k if k else Decimal(1)) / math.factorial(k) * (-x).exp()  # Decimal(0)**0 is undefined
    return float((1 - L * D) * s)


def md1_wait_quantile(q: float, lam: float, d: float) -> float:
    if lam * d >= 1:
        return math.inf
    lo, hi = 0.0, d
    while md1_wait_cdf(hi, lam, d) < q:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if md1_wait_cdf(mid, lam, d) < q else (lo, mid)
    return hi


def md1_slo_capacity(service_s: float, prefill_s: float, ttft_bound_s: float = 1.0, q: float = 0.95) -> float:
    """λ* such that the q-quantile of TTFT = W + prefill equals the bound (the analytic SLO capacity)."""
    lo, hi = 1e-6, (1 - 1e-9) / service_s
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if md1_wait_quantile(q, mid, service_s) + prefill_s <= ttft_bound_s else (lo, mid)
    return lo


def simulate_sequential(arrivals_s: list[float], service_s: float, prefill_s: float, per_token_s: float,
                        n_tokens: int, t0_ns: int = 10**12) -> list[dict]:
    """Request records of a FIFO single server with deterministic service, driven by the given arrival times.
    Used as a no-wall-clock probe in tests (a discrete-event simulation of the fake backend)."""
    recs, free = [], 0.0
    for i, a in enumerate(arrivals_s):
        start = max(a, free)
        free = start + service_s
        chunks = [start + prefill_s + j * per_token_s for j in range(n_tokens)]
        ns = [t0_ns + round(c * 1e9) for c in chunks]
        recs.append({"i": i, "sample_id": f"s{i}", "t_sched_ns": t0_ns + round(a * 1e9),
                     "t_send_ns": t0_ns + round(a * 1e9), "t_first_ns": ns[0], "t_last_ns": ns[-1],
                     "chunk_times_ns": ns, "n_out": n_tokens, "status": "ok", "error": None, "output_text": "x",
                     "t_asr_ms": None, "warmup": False})
    return recs


# --- search --------------------------------------------------------------------------------------------------

ProbeFn = Callable[[float, int], dict]  # (rate_rps, repeat index) -> summary.json dict (+ "run_id")


def _num(x):
    return math.inf if x is None else x


def point_verdict(summaries: list[dict], slo: metrics.Slo, tier_key: str = "slo") -> dict:
    """Median-based verdict over a point's repeats (SPEC §7.1: report the median), for one SLO tier.

    ``tier_key`` names the summary block of the tier ("slo" = strict, "slo_relaxed" = v1.4 relaxed). An early-stopped
    run counts as failing (SPEC 7.3): its P95 TTFT over the completed requests is replaced by infinity. If a run has
    no verdict for this tier (``summary[tier_key]`` is null: stopped at the strict bound, SPEC 7.3 v1.4), the point is
    not judged for the tier (``meets`` = None)."""
    if any(tier_key in s and s[tier_key] is None for s in summaries):
        return {"n_runs": len(summaries), "meets": None, "success_rate": None, "ttft_p95_s": None,
                "tpot_p95_s": None, "note": "not judged for this tier: a run was early-stopped at a lower bound"}
    med = {
        "success_rate": statistics.median(s["success_rate"] for s in summaries),
        "ttft_p95_s": statistics.median(math.inf if s.get("early_stopped") else _num(s["latency"]["ttft_s"]["p95"])
                                        for s in summaries),
        "tpot_p95_s": statistics.median(_num(s["latency"]["tpot_s"]["p95"]) for s in summaries),
    }
    meets = metrics.slo_verdict(slo, success_rate=med["success_rate"],
                                ttft_p95_s=None if math.isinf(med["ttft_p95_s"]) else med["ttft_p95_s"],
                                tpot_p95_s=None if math.isinf(med["tpot_p95_s"]) else med["tpot_p95_s"])
    return {"n_runs": len(summaries), "meets": meets,
            **{k: (None if isinstance(v, float) and math.isinf(v) else v) for k, v in med.items()}}


def censored_strict_result(summaries: list[dict], *, rate_rps: float, slo: metrics.Slo = metrics.TEXT_SLO,
                           min_runs: int = 3) -> dict:
    """SPEC 7.3 v1.4 censored strict test for request-level batchers: 3 runs at λ = 0.05 req/s (``text-r0.05-n70-s1``).

    - The point fails the strict SLO (the median of the 3 runs' P95 TTFT exceeds 1.0 s, or TPOT / success fail) →
      strict capacity "< 0.05 req/s (< 0.5 users), censored". No strict sweep is needed. All values are reported.
    - The point meets the strict SLO → not censored: a real strict sweep (SPEC 7.3) or a CR is required.
    ``summaries``: the valid runs (send lag OK), each with its ``run_id``."""
    if len(summaries) < min_runs:
        raise ValueError(f"censored strict test needs >= {min_runs} valid runs (SPEC 7.3 v1.4), got {len(summaries)}")
    v = point_verdict(summaries, slo)
    users = 10 * rate_rps
    runs = [{"run_id": s.get("run_id"), "ttft_p95_s": s["latency"]["ttft_s"]["p95"],
             "tpot_p95_s": s["latency"]["tpot_s"]["p95"], "success_rate": s["success_rate"],
             "n_measured": s["n_measured"], "early_stopped": bool(s.get("early_stopped"))} for s in summaries]
    out = {"tier": "strict", "slo": slo.name, "method": "censored strict test (SPEC 7.3 v1.4)", "rate_rps": rate_rps,
           "users": users, "runs": runs, "run_ids": [r["run_id"] for r in runs],
           "median_ttft_p95_s": v["ttft_p95_s"], "median_tpot_p95_s": v["tpot_p95_s"],
           "median_success_rate": v["success_rate"], "meets": v["meets"], "censored": not v["meets"],
           "capacity_rps": None, "capacity_users": None}
    if v["meets"]:
        out.update(label=f"meets the strict SLO at {rate_rps:g} req/s: not censored",
                   action="a real strict sweep (SPEC 7.3) is required, or a CR if the GPU budget does not allow it")
    else:
        ttft_fail = v["ttft_p95_s"] is None or v["ttft_p95_s"] > slo.ttft_p95_max_s
        out.update(upper_bound_rps=rate_rps, upper_bound_users=users,
                   label=f"< {rate_rps:g} req/s (< {users:g} users), censored",
                   reason=("median P95 TTFT exceeds the strict bound" if ttft_fail
                           else "the point fails the strict SLO on TPOT or success rate"))
    return out


def _round_rate(x: float) -> float:
    return float(f"{x:.4g}")


def cached_probe(probe: ProbeFn, cache: dict[float, list[dict]], tier_key: str = "slo") -> ProbeFn:
    """A probe that reuses earlier runs at the same rate before running new ones (SPEC 7.3 v1.4: "a run that
    completes counts for both tiers, so sweep points can be shared"). ``cache``: rate -> summaries in run order,
    shared between the searches of one sweep; new runs are appended to it. Each wrapper consumes every cached run at
    most once, in order; a run with no verdict for ``tier_key`` (early-stopped at the strict bound) is skipped."""
    used: dict[float, int] = {}

    def p(rate: float, rep: int) -> dict:
        lst = cache.setdefault(rate, [])
        k = used.get(rate, 0)
        while k < len(lst):
            s = lst[k]
            k += 1
            if not (tier_key in s and s[tier_key] is None):
                used[rate] = k
                return s
        used[rate] = k
        s = probe(rate, rep)
        lst.append(s)
        used[rate] = len(lst)
        return s

    return p


def capacity_search(probe: ProbeFn, *, start_rps: float, slo: metrics.Slo, rel_tol: float = 0.10,
                    max_bisect: int = 3, repeats: int = 3, max_doublings: int = 12, max_halvings: int = 6,
                    max_invalid_retries: int = 2, tier_key: str = "slo",
                    initial_bracket: tuple[float, float] | None = None, max_rps: float | None = None,
                    log: Callable[[str], None] = lambda s: None) -> dict:
    """``tier_key``: the summary block judged ("slo" strict, "slo_relaxed" relaxed; SPEC 7.3 v1.4). ``slo`` must be
    that tier's SLO.

    ``initial_bracket`` (v1.6, P6-AC0(c) re-check): start from a known bracket [lo, hi] instead of steps 1-2. Both
    points get ``repeats`` runs. If lo passes and hi fails, the bracket held. If lo fails, the search continues
    downward (halve from lo until a point passes, then bisect); if hi passes too, upward (double from hi until a
    point fails, then bisect): "continue the SPEC 7.3 search until it is bracketed again". Then step 4 as usual.

    ``max_rps`` (P6 speech): the largest rate a valid probe can have (speech traces are capped at the 265 test
    samples, SPEC 4.1, so a 60 s window exists only up to ~3.97 req/s). Doubling is clamped to it; if the SLO still
    holds at max_rps the result is an open upper bracket [max_rps, None] with a note (a CR is needed to go higher)."""
    tier = {v: k for k, v in metrics.TIER_KEYS.items()}[tier_key]

    def tier_meets(s: dict, key: str):
        b = s.get(key)
        return None if b is None else b["meets"]

    runs: dict[float, list[dict]] = {}  # rate -> valid summaries
    events: list[dict] = []

    def run(rate: float, phase: str) -> bool:
        rate = _round_rate(rate)
        rep = len(runs.get(rate, []))
        for attempt in range(max_invalid_retries + 1):
            s = probe(rate, rep)
            valid = s["send_lag_ms"]["valid"]
            events.append({"rate_rps": rate, "users": 10 * rate, "phase": phase, "repeat": rep,
                           "run_id": s.get("run_id"), "meets": tier_meets(s, tier_key),
                           "meets_strict": tier_meets(s, "slo"), "meets_relaxed": tier_meets(s, "slo_relaxed"),
                           "send_lag_valid": valid,
                           "early_stopped": s.get("early_stopped", False),
                           "ttft_p95_s": s["latency"]["ttft_s"]["p95"], "tpot_p95_s": s["latency"]["tpot_s"]["p95"],
                           "success_rate": s["success_rate"]})
            if valid:
                runs.setdefault(rate, []).append(s)
                break
            log(f"  rate {rate:g}: send lag invalid (attempt {attempt + 1}), re-running")
        else:
            raise RuntimeError(f"rate {rate}: send lag invalid after {max_invalid_retries + 1} attempts")
        v = bool(point_verdict(runs[rate], slo, tier_key)["meets"])
        log(f"  [{phase}] rate {rate:g} req/s ({10 * rate:g} users): {'PASS' if v else 'FAIL'}")
        return v

    def verdict(rate: float) -> bool:
        return bool(point_verdict(runs[_round_rate(rate)], slo, tier_key)["meets"])

    recheck = None
    lo = hi = None
    if initial_bracket is not None:
        lo0, hi0 = (_round_rate(x) for x in initial_bracket)
        if not lo0 < hi0:
            raise ValueError(f"initial_bracket needs lo < hi, got {initial_bracket}")
        for r in (lo0, hi0):
            while len(runs.get(r, [])) < repeats:
                run(r, "recheck")
        lo_ok, hi_ok = verdict(lo0), verdict(hi0)
        recheck = {"initial_bracket_rps": [lo0, hi0]}
        if lo_ok and not hi_ok:
            lo, hi = lo0, hi0
            recheck["outcome"] = "bracket held"
        elif not lo_ok:
            recheck["outcome"] = "lower point failed: searched downward"
            hi, rate = lo0, _round_rate(lo0 / 2)
            for _ in range(max_halvings):
                if run(rate, "halve"):
                    lo = rate
                    break
                hi, rate = rate, _round_rate(rate / 2)
            if lo is None:
                return _result(None, hi, runs, events, slo, tier, tier_key, recheck=recheck,
                               note="no passing rate found by halving from the re-checked lower point")
        else:
            recheck["outcome"] = "upper point passed: searched upward"
            lo = hi0
            for _ in range(max_doublings):
                if max_rps is not None and lo >= max_rps:
                    break
                rate = _round_rate(lo * 2 if max_rps is None else min(lo * 2, max_rps))
                if run(rate, "double"):
                    lo = rate
                else:
                    hi = rate
                    break
            if hi is None:
                return _result(lo, None, runs, events, slo, tier, tier_key, recheck=recheck,
                               note=_never_failed(lo, max_rps))
    # 1-2: find a passing start, then double until failure
    rate = _round_rate(start_rps)
    for _ in range(0 if recheck else max_halvings + 1):
        if run(rate, "start"):
            lo = rate
            break
        hi = rate
        rate = _round_rate(rate / 2)
    if lo is None:
        return _result(None, hi, runs, events, slo, tier, tier_key,
                       note="no passing rate found by halving from start")
    if hi is None and recheck is None:
        for _ in range(max_doublings):
            if max_rps is not None and lo >= max_rps:
                break
            rate = _round_rate(lo * 2 if max_rps is None else min(lo * 2, max_rps))
            if run(rate, "double"):
                lo = rate
            else:
                hi = rate
                break
        if hi is None:
            if max_rps is not None and lo >= max_rps:  # a reported (open-bracket) point still needs its repeats
                while len(runs[lo]) < repeats:
                    run(lo, "confirm")
                if not verdict(lo):  # max_rps failed on confirmation: it is the upper bracket point after all
                    below = max((r for r in runs if r < lo and verdict(r)), default=None)
                    return _result(below, lo, runs, events, slo, tier, tier_key,
                                   note="max_rps failed on confirmation; bracket not bisected")
            return _result(lo, None, runs, events, slo, tier, tier_key, note=_never_failed(lo, max_rps))

    # 3: bisection
    def bisect(lo: float, hi: float) -> tuple[float, float]:
        for _ in range(max_bisect):
            mid = _round_rate((lo + hi) / 2)
            if (hi - lo) / 2 <= rel_tol * mid or mid in (lo, hi):
                break
            if run(mid, "bisect"):
                lo = mid
            else:
                hi = mid
        return lo, hi

    lo, hi = bisect(lo, hi)

    # 4: confirm both bracketing points with `repeats` runs each; move the bracket if a verdict flips
    for _ in range(4):
        for r in (lo, hi):
            while len(runs[r]) < repeats:
                run(r, "confirm")
        lo_ok, hi_ok = verdict(lo), verdict(hi)
        if lo_ok and not hi_ok:
            break
        probed = sorted(runs)
        if not lo_ok:  # capacity is below lo: new bracket [largest passing rate below lo, lo]
            below = [r for r in probed if r < lo and verdict(r)]
            hi = lo
            if below:
                lo = below[-1]
            else:  # (P6) nothing below was probed or passed: halve on downward, then bisect, then confirm again
                rate, lo = _round_rate(hi / 2), None
                for _ in range(max_halvings):
                    if rate in runs and not verdict(rate):
                        hi, rate = rate, _round_rate(rate / 2)
                        continue
                    if run(rate, "halve"):
                        lo = rate
                        break
                    hi, rate = rate, _round_rate(rate / 2)
                if lo is None:
                    return _result(None, hi, runs, events, slo, tier, tier_key, recheck=recheck,
                                   note="bracket lower point failed on confirmation; no passing rate found by "
                                        "halving below it")
                lo, hi = bisect(lo, hi)
        else:  # hi passed: new bracket [hi, smallest failing rate above hi]
            above = [r for r in probed if r > hi and not verdict(r)]
            lo = hi
            if not above:
                return _result(lo, None, runs, events, slo, tier, tier_key, recheck=recheck,
                               note="bracket upper point passed on confirmation")
            hi = above[0]
    return _result(lo, hi, runs, events, slo, tier, tier_key, recheck=recheck)


def _never_failed(lo: float, max_rps: float | None) -> str:
    if max_rps is not None and lo >= max_rps:
        return (f"SLO still met at max_rps = {max_rps:g} req/s, the largest rate a valid probe can have: capacity >= "
                "that, upper bracket not measured (a CR is needed to go higher)")
    return "SLO never failed within max_doublings"


def _result(lo, hi, runs, events, slo, tier="strict", tier_key="slo", note=None, recheck=None) -> dict:
    out = {
        "slo": slo.name,
        "tier": tier,  # v1.4 (ARCH 3.5): which tier this sweep searched
        "censored": False if tier == "strict" else None,  # a search result is never censored; n/a for relaxed
        "capacity_rps": lo,
        "capacity_users": None if lo is None else 10 * lo,
        "bracket_rps": [lo, hi],
        "bracket_users": [None if lo is None else 10 * lo, None if hi is None else 10 * hi],
        "points": [{"rate_rps": r, "users": 10 * r, **point_verdict(s, slo, tier_key),
                    "run_ids": [x.get("run_id") for x in s]} for r, s in sorted(runs.items())],
        "events": events,
        "note": note,
    }
    if recheck is not None:
        out["recheck"] = recheck
    return out
