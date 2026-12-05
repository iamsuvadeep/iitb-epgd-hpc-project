"""Trace-replay capacity for one-at-a-time backends (SPEC §7.5, ARCH §3.6, ADR-009).

**Why it is valid.** A server that runs exactly one request at a time does the same work on a request whatever is
queued behind it. So, given each request's *service time* S (how long it occupies the server) and *first-token delay*
F (start of service → first token), the whole queue follows from the arrival times alone (FIFO, the Lindley
recursion):

    start_i  = max(arrival_i, finish_{i-1})
    finish_i = start_i + S_i
    TTFT_i   = (start_i - arrival_i) + F_i        (queueing wait + first-token delay)
    TPOT_i   = the measured value (decode speed does not depend on the queue)

**Step 1 (input):** back-to-back service-time runs (``loadgen.mode: back_to_back``): per test sample, S = median
E2E, F = median TTFT, TPOT = median TPOT over the repeats (client-side, so HTTP overhead is included exactly as in a
real run).

**Step 2 (search):** for a rate λ, generate the trace the real protocol would use (same generator, seed and n,
SPEC §7.1 warm-up excluded from the percentiles but still queued), replay it and judge the SLO. With a fixed seed the
generator's arrival times at rate λ are the rate-1 times divided by λ (``numpy`` scales one set of exponential
draws), so every wait is non-decreasing in λ and the SLO verdict flips exactly once: bisection is exact. The search
narrows the bracket [last pass, first fail] until hi/lo − 1 ≤ 2 %. Capacity = lo.

**Spread:** P95 TTFT at the capacity λ over 20 trace seeds (10th–90th percentile): one seed is one random arrival
pattern, and at low utilisation P95 TTFT is set by the few requests that happen to queue.

**Step 3 (validation, MUST pass before the capacity is reported):** (a) the real low-load runs replayed on their own
trace (median of the 3 repeats); (b) one real run at the capacity λ, rounded *down* to the generator's resolution
(0.001 req/s, so the run never exceeds the replay capacity). Check: |predicted − measured| ≤ max(20 % of measured,
0.2 s). The replay also *predicts* (b) before it runs, so the prediction is on record first.

**v1.3 (ADR-010, CR-001): idle-start calibration and a 3-part validation.** Back-to-back runs keep the GPU busy, so
its clocks stay high; in an open-loop run a request that arrives at an *idle* GPU starts on lowered clocks (P3:
+35 ms to the first token, 1-3 % slower decode). A request that queues starts right after the previous one finishes,
which is the back-to-back condition. So replay is state-dependent: an idle start uses S x k_S and F + d_F, a queued
start uses S and F. k_S and d_F come from the measured idle starts of the (a) low-load runs only (``real_starts``,
``calibration_factors``). Validation: (i) structure check, each real run replayed with its *own* S_real/F_real (MUST,
+-5 % or 0.05 s); (ii) end-to-end check of the (b) run with the calibrated inputs (+-20 % or 0.2 s); (iii) capacity
three ways (uncalibrated, calibrated, (b)'s own factors). ``outcome`` applies SPEC 7.5 "Outcomes".

Assumptions (stated in replay.json): every request succeeds (success rate 1.0), and S, F, TPOT of a sample are the
same under load as back to back apart from the idle-start effect (true for a one-at-a-time server; checked by
validation).
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from llmserve.analysis import metrics

RATE_RESOLUTION = 0.001  # req/s: the resolution used for the validation run's trace (validation_rate)
TOL_REL, TOL_ABS_S = 0.20, 0.2  # SPEC 7.5 step 3 (ii) end-to-end check
STRUCT_TOL_REL, STRUCT_TOL_ABS_S = 0.05, 0.05  # SPEC 7.5 step 3 (i) structure check (v1.3)
RANGE_REL_MAX = 0.10  # SPEC 7.5 "Outcomes": the (iii) capacities must agree within +-10 % of the calibrated one


# --- core maths ----------------------------------------------------------------------------------------------

def lindley(arrivals: Sequence[float], service: Sequence[float], first: Sequence[float], *, k_s: float = 1.0,
            d_f: float = 0.0) -> dict[str, list]:
    """FIFO single server: start, finish and TTFT of every request (seconds, same origin as ``arrivals``).

    State-dependent calibration (SPEC 7.5 step 2a): a request that starts on an idle server (arrival >= the previous
    finish, ties included) uses S x ``k_s`` and F + ``d_f``; a queued request uses S and F unchanged. The defaults
    (1, 0) give the plain recursion."""
    start, finish, ttft, idle = [], [], [], []
    free = -math.inf
    for a, s, f in zip(arrivals, service, first, strict=True):
        is_idle = a >= free
        st = a if is_idle else free
        s_i, f_i = (s * k_s, f + d_f) if is_idle else (s, f)
        free = st + s_i
        start.append(st)
        finish.append(free)
        ttft.append(st - a + f_i)
        idle.append(is_idle)
    return {"start": start, "finish": finish, "ttft": ttft, "idle": idle}


def real_starts(recs: Sequence[dict]) -> dict[str, list]:
    """Real service start of each request of a one-at-a-time run, in send order (SPEC 7.5 step 2a).

    start_i = max(t_send_i, t_last of the previous request); idle start iff start_i = t_send_i. S_real = t_last -
    start, F_real = t_first - start. Seconds on the records' clock (``t_*_ns`` / 1e9)."""
    start, idle, s_real, f_real = [], [], [], []
    free = -math.inf
    for r in recs:
        if r.get("status") != "ok" or r.get("t_last_ns") is None or r.get("t_first_ns") is None:
            raise ValueError(f"request {r.get('i')} ({r.get('sample_id')}) did not succeed: replay assumes success "
                             "rate 1.0 (SPEC 7.5)")
        send, first, last = r["t_send_ns"] / 1e9, r["t_first_ns"] / 1e9, r["t_last_ns"] / 1e9
        st = max(send, free)
        start.append(st)
        idle.append(st == send)
        s_real.append(last - st)
        f_real.append(first - st)
        free = last
    return {"start": start, "idle": idle, "S_real": s_real, "F_real": f_real}


def calibration_factors(runs: dict[str, Sequence[dict]], table: dict[str, dict]) -> dict:
    """Idle-start factors (SPEC 7.5 step 2a): per run, k_S = median S_real/S and d_F = median F_real - F over the
    measured idle-start requests (S, F = the back-to-back values of the same sample); then medians over the runs.
    ``runs``: run ID -> records in send order."""
    per_run = []
    for run_id, recs in runs.items():
        recs = sorted(recs, key=lambda r: r["i"])
        st = real_starts(recs)
        meas = [j for j, r in enumerate(recs) if not r.get("warmup")]
        idle = [j for j in meas if st["idle"][j]]
        if not idle:
            raise ValueError(f"run {run_id}: no measured idle-start request, cannot derive idle-start factors")
        per_run.append({"run_id": run_id, "n_idle_measured": len(idle), "n_queued_measured": len(meas) - len(idle),
                        "k_S": statistics.median(st["S_real"][j] / table[recs[j]["sample_id"]]["S"] for j in idle),
                        "d_F_s": statistics.median(st["F_real"][j] - table[recs[j]["sample_id"]]["F"]
                                                   for j in idle)})
    return {"k_S": statistics.median(p["k_S"] for p in per_run),
            "d_F_s": statistics.median(p["d_F_s"] for p in per_run),
            "source_run_ids": [p["run_id"] for p in per_run], "per_run": per_run,
            "rule": "per run: median over measured idle starts of S_real/S and F_real - F; then median over runs "
                    "(SPEC 7.5 step 2a)"}


def overall_scale(runs: dict[str, Sequence[dict]], table: dict[str, dict]) -> dict:
    """SPEC 7.5 (iv) (v1.5, ADR-012): the (b) run's overall slowdown against the step-1 service times. Per run, k_all =
    median S_real/S over **all** measured requests (idle starts and queued ones, unlike ``calibration_factors``, which
    sees idle starts only); then the median over runs. ``runs``: run ID -> records in send order."""
    per_run = []
    for run_id, recs in runs.items():
        recs = sorted(recs, key=lambda r: r["i"])
        st = real_starts(recs)
        meas = [j for j, r in enumerate(recs) if not r.get("warmup")]
        if not meas:
            raise ValueError(f"run {run_id}: no measured request, cannot derive the overall scale")
        per_run.append({"run_id": run_id, "n_measured": len(meas), "n_idle": sum(st["idle"][j] for j in meas),
                        "k_all": statistics.median(st["S_real"][j] / table[recs[j]["sample_id"]]["S"] for j in meas)})
    return {"k_all": statistics.median(p["k_all"] for p in per_run),
            "source_run_ids": [p["run_id"] for p in per_run], "per_run": per_run,
            "rule": "per run: median over all measured requests of S_real/S; then median over runs "
                    "(SPEC 7.5 (iv))"}


def variant_iv_inputs(table: dict[str, dict], cal: dict | None, k_all: float) -> tuple[dict[str, dict], dict]:
    """Inputs of the (iv) variant: every S scaled by ``k_all`` (idle and queued starts alike), plus the step-2a F shift
    for idle starts. The idle-start S factor k_S is *not* applied on top: the overall scale replaces it. Returns the
    scaled copy of ``table`` and the calibration dict to pass to the replay (k_S = 1)."""
    scaled = {sid: {**row, "S": row["S"] * k_all} for sid, row in table.items()}
    return scaled, {"k_S": 1.0, "d_F_s": cal["d_F_s"] if cal else 0.0}


def range_rel(cap: float, others: Sequence[float | None]) -> float | None:
    """Largest relative deviation of the other capacities from the calibrated one (SPEC 7.5 Outcomes); None when the
    calibrated capacity is 0."""
    if cap <= 0:
        return None
    return max((abs(c - cap) / cap for c in others if c is not None), default=0.0)


def _range(vals: list[float]) -> list[float] | None:
    return [min(vals), max(vals)] if vals else None


def service_table(runs: Sequence[Sequence[dict]]) -> dict[str, dict]:
    """Per-sample medians and min–max of S (E2E), F (TTFT) and TPOT over service-time runs (measured ok records)."""
    acc: dict[str, dict[str, list[float]]] = {}
    for recs in runs:
        for r in recs:
            if r.get("warmup") or r.get("status") != "ok":
                continue
            d = acc.setdefault(r["sample_id"], {"S": [], "F": [], "TPOT": []})
            d["S"].append(metrics.e2e_s(r))
            d["F"].append(metrics.ttft_s(r))
            t = metrics.tpot_s(r)
            if t is not None:
                d["TPOT"].append(t)
    out = {}
    for sid, d in sorted(acc.items()):
        out[sid] = {"S": statistics.median(d["S"]), "F": statistics.median(d["F"]),
                    "TPOT": statistics.median(d["TPOT"]) if d["TPOT"] else None,
                    "S_range": _range(d["S"]), "F_range": _range(d["F"]), "TPOT_range": _range(d["TPOT"]),
                    "n_repeats": len(d["S"])}
    return out


def _kd(cal: dict | None) -> tuple[float, float]:
    return (cal["k_S"], cal["d_F_s"]) if cal else (1.0, 0.0)


def replay_rows(rows: Sequence[dict], table: dict[str, dict], *, slo: metrics.Slo,
                n_warmup: int | None = None, cal: dict | None = None) -> dict:
    """Replay one trace (rows with ``t_offset_s`` and ``sample_id``) and judge the SLO on the measured requests.
    ``cal``: idle-start factors {k_S, d_F_s} (state-dependent, SPEC 7.5 step 2a); None = uncalibrated."""
    missing = sorted({r["sample_id"] for r in rows} - set(table))
    if missing:
        raise ValueError(f"no service time for {len(missing)} samples, e.g. {missing[:3]}")
    arr = [r["t_offset_s"] for r in rows]
    s = [table[r["sample_id"]]["S"] for r in rows]
    f = [table[r["sample_id"]]["F"] for r in rows]
    k_s, d_f = _kd(cal)
    q = lindley(arr, s, f, k_s=k_s, d_f=d_f)
    k = metrics.warmup_count(len(rows)) if n_warmup is None else n_warmup
    meas = range(k, len(rows))
    ttft = [q["ttft"][i] for i in meas]
    tpot = [table[rows[i]["sample_id"]]["TPOT"] for i in meas]
    tpot = [t for t in tpot if t is not None]
    p95_ttft, p95_tpot = metrics.percentile(ttft, 95), metrics.percentile(tpot, 95)
    return {"n": len(rows), "n_warmup": k, "n_measured": len(ttft), "ttft_p95_s": p95_ttft, "tpot_p95_s": p95_tpot,
            "ttft_p50_s": metrics.percentile(ttft, 50), "ttft_min_s": min(ttft) if ttft else None,
            "ttft_zero_load_p95_s": metrics.percentile([f[i] + d_f for i in meas], 95),
            "n_idle_start_measured": sum(q["idle"][i] for i in meas),
            "max_wait_s": max((q["start"][i] - arr[i] for i in meas), default=None),
            "meets": metrics.slo_verdict(slo, success_rate=1.0, ttft_p95_s=p95_ttft, tpot_p95_s=p95_tpot)}


def _trace(manifest, msha, rate, n, seed):
    from llmserve.workload import traces

    return traces.make_trace(manifest, msha, "text", rate, n, seed)


def search_capacity(table: dict[str, dict], manifest: list[dict], msha: str, *, n: int, seed: int,
                    slo: metrics.Slo, start_rps: float, rel_tol: float = 0.02, max_steps: int = 200,
                    cal: dict | None = None) -> dict:
    """Largest λ whose replayed trace meets the SLO, to hi/lo − 1 ≤ rel_tol. See the module docstring."""
    points: dict[float, dict] = {}
    s_min = min(r["S"] for r in table.values())

    def ok(rate: float) -> bool:
        if rate not in points:
            h, rows = _trace(manifest, msha, rate, n, seed)
            if rows[-1]["t_offset_s"] < 1e-3 * s_min:
                raise ValueError(f"the SLO is met even when all n={n} requests arrive at once (rate {rate:.4g} "
                                 "req/s): this trace is too short to bound the capacity; use a larger n")
            points[rate] = {"rate_rps": rate, "trace_id": h["trace_id"], "seed": seed, "n": n,
                            **replay_rows(rows, table, slo=slo, cal=cal)}
        return points[rate]["meets"]

    note = None
    lo, hi = None, None
    r = start_rps
    if ok(r):
        lo = r
        while ok(r * 2):
            r *= 2
            lo = r
            if len(points) > max_steps:
                raise RuntimeError("no failing rate found")
        hi = r * 2
    else:
        hi = r
        for _ in range(40):
            r /= 2
            if ok(r):
                lo = r
                break
            hi = r
    if lo is None:
        p = points[min(points)]
        why = ("P95 TPOT exceeds the SLO at every rate" if p["tpot_p95_s"] is None or p["tpot_p95_s"]
               > slo.tpot_p95_max_s else "P95 TTFT exceeds the SLO even without queueing")
        note = f"no rate meets the SLO: {why} (TPOT and the first-token delay do not depend on the queue)"
        return {"capacity_rps": 0.0, "capacity_users": 0.0, "bracket_rps": [0.0, hi], "note": note,
                "points": sorted(points.values(), key=lambda p: p["rate_rps"])}
    while hi / lo - 1 > rel_tol:
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return {"capacity_rps": lo, "capacity_users": 10 * lo, "bracket_rps": [lo, hi], "note": note,
            "points": sorted(points.values(), key=lambda p: p["rate_rps"])}


def spread(table, manifest, msha, *, rate: float, n: int, seeds: Sequence[int], slo: metrics.Slo,
           cal: dict | None = None) -> dict:
    """P95 TTFT at ``rate`` over several trace seeds (10th/50th/90th percentile across seeds)."""
    vals = []
    for sd in seeds:
        _, rows = _trace(manifest, msha, rate, n, sd)
        vals.append(replay_rows(rows, table, slo=slo, cal=cal)["ttft_p95_s"])
    return {"rate_rps": rate, "n": n, "n_seeds": len(seeds), "seeds": list(seeds), "ttft_p95_by_seed_s": vals,
            "ttft_p95_p10_s": float(np.percentile(vals, 10)), "ttft_p95_p50_s": float(np.percentile(vals, 50)),
            "ttft_p95_p90_s": float(np.percentile(vals, 90)),
            "share_of_seeds_meeting_ttft": sum(v <= slo.ttft_p95_max_s for v in vals) / len(vals)}


def check(measured: float, predicted: float) -> dict:
    tol = max(TOL_REL * measured, TOL_ABS_S)
    return {"measured_ttft_p95_s": measured, "predicted_ttft_p95_s": predicted, "tolerance_s": tol,
            "abs_error_s": abs(predicted - measured),
            "rel_error": (predicted - measured) / measured if measured else None,
            "passed": abs(predicted - measured) <= tol}


def check_structure(measured: float, predicted: float) -> dict:
    """SPEC 7.5 step 3 (i): |predicted - measured| <= max(5 % of measured, 0.05 s)."""
    tol = max(STRUCT_TOL_REL * measured, STRUCT_TOL_ABS_S)
    return {"measured_ttft_p95_s": measured, "predicted_ttft_p95_s": predicted, "tolerance_s": tol,
            "abs_error_s": abs(predicted - measured),
            "rel_error": (predicted - measured) / measured if measured else None,
            "passed": abs(predicted - measured) <= tol}


def outcome(*, structure_passed: bool | None, e2e_b: dict, range_rel: float | None) -> dict:
    """SPEC 7.5 "Outcomes" (v1.3): which capacity may be reported, and under which label.

    The method holds only if (i) passes and the (iii) capacities agree within +-10 %; otherwise fall back to a
    sweep, whatever (ii) says (third bullet). If it holds: (ii) pass -> validated; (ii) fail -> report the
    calibrated capacity with its range and the end-to-end error."""
    if structure_passed is None or e2e_b.get("status") != "done":
        return {"outcome": "pending", "reportable": False,
                "label": "trace-replay, NOT validated (validation pending; do not report as capacity)"}
    if not structure_passed or range_rel is None or range_rel > RANGE_REL_MAX:
        why = ("structure check (i) failed" if not structure_passed else
               "the (iii) capacity range is unknown" if range_rel is None else
               f"the (iii) capacity range is {range_rel:.1%} > {RANGE_REL_MAX:.0%}")
        return {"outcome": "fallback", "reportable": False,
                "label": f"trace-replay, NOT valid ({why}): fall back to a real SPEC 7.3 sweep"}
    if e2e_b["passed"]:
        return {"outcome": "validated", "reportable": True, "label": "trace-replay (calibrated), validated"}
    err = e2e_b["predicted_ttft_p95_s"] - e2e_b["measured_ttft_p95_s"]
    return {"outcome": "e2e_failed_capacity_agrees", "reportable": True,
            "label": f"trace-replay (calibrated); end-to-end check failed by {err:+.3f} s ({e2e_b['rel_error']:+.1%})"}


def validation_rate(capacity_rps: float) -> float:
    """Capacity rounded *down* to the generator resolution (0.001 req/s)."""
    return round(math.floor(capacity_rps / RATE_RESOLUTION + 1e-9) * RATE_RESOLUTION, 3)


# --- llmserve replay -----------------------------------------------------------------------------------------

def _valid_runs(exp_dir: Path) -> list[Path]:
    from llmserve.analysis import aggregate

    if not exp_dir.is_dir():
        return []
    return [rd for rd in aggregate.run_dirs(exp_dir)
            if json.loads((rd / "summary.json").read_text())["send_lag_ms"]["valid"]]


def _load_runs(exp_dir: Path, root: Path) -> dict:
    """Valid runs of one experiment: run ID -> (records in send order, trace rows, measured P95 TTFT)."""
    from llmserve.analysis import aggregate
    from llmserve.workload import traces

    out = {}
    for rd in _valid_runs(exp_dir):
        meta = json.loads((rd / "meta.json").read_text())
        _, rows = traces.load_trace(root / meta["config"]["workload"]["trace"])
        out[rd.name] = {"recs": sorted(aggregate.load_requests(rd), key=lambda r: r["i"]), "rows": rows,
                        "trace_id": meta["trace_id"], "offered_rps": meta["offered_rps"],
                        "measured_ttft_p95_s": json.loads((rd / "summary.json").read_text())
                        ["latency"]["ttft_s"]["p95"]}
    return out


def _err_stats(pred: list[float], real: list[float]) -> dict:
    rel = [(p - r) / r for p, r in zip(pred, real, strict=True)]
    if not rel:
        return {"n": 0}
    return {"n": len(rel), "rel_error_median": statistics.median(rel),
            "rel_error_p10": float(np.percentile(rel, 10)), "rel_error_p90": float(np.percentile(rel, 90)),
            "abs_error_median_s": statistics.median(abs(p - r) for p, r in zip(pred, real, strict=True))}


def structure_check(run_id: str, run: dict, table: dict, cal: dict | None) -> dict:
    """SPEC 7.5 step 3 (i): replay the run's trace arrivals with its own S_real, F_real; compare P95 TTFT with the
    measured value. Also the per-request error of the step-1 inputs (calibrated and not) against S_real, separately
    for idle-start and queued requests (reported, no threshold)."""
    recs, rows = run["recs"], {r["i"]: r for r in run["rows"]}
    st = real_starts(recs)
    arr = [rows[r["i"]]["t_offset_s"] for r in recs]
    own = lindley(arr, st["S_real"], st["F_real"])
    meas = [j for j, r in enumerate(recs) if not r.get("warmup")]
    out = {"run_id": run_id, "trace_id": run["trace_id"], "n_measured": len(meas),
           **check_structure(run["measured_ttft_p95_s"], metrics.percentile([own["ttft"][j] for j in meas], 95)),
           "n_idle_start_measured": sum(st["idle"][j] for j in meas),
           "queued_same_as_replay": [j for j in meas if not own["idle"][j]] == [j for j in meas if not st["idle"][j]]}
    k_s, _ = _kd(cal)
    s_err = {}
    for name, sel in (("idle", True), ("queued", False)):
        js = [j for j in meas if st["idle"][j] == sel]
        real = [st["S_real"][j] for j in js]
        base = [table[recs[j]["sample_id"]]["S"] for j in js]
        s_err[name] = {"uncalibrated": _err_stats(base, real),
                       "calibrated": _err_stats([b * (k_s if sel else 1.0) for b in base], real) if cal else None}
    out["s_error"] = s_err
    return out


def end_to_end(runs: dict, table: dict, slo: metrics.Slo, cal: dict | None, exp_id: str) -> dict:
    """SPEC 7.5 step 3 (ii): calibrated replay of the runs' trace vs measured P95 TTFT (median over repeats)."""
    if not runs:
        return {"status": "pending", "exp_id": exp_id}
    trace_ids = sorted({r["trace_id"] for r in runs.values()})
    if len(trace_ids) != 1:
        raise ValueError(f"{exp_id}: validation runs use several traces {trace_ids}")
    rows = next(iter(runs.values()))["rows"]
    pred = replay_rows(rows, table, slo=slo, cal=cal)
    pred_unc = replay_rows(rows, table, slo=slo)
    meas = [r["measured_ttft_p95_s"] for r in runs.values()]
    out = {"status": "done", "exp_id": exp_id, "run_ids": list(runs), "trace_id": trace_ids[0],
           "rate_rps": next(iter(runs.values()))["offered_rps"], "measured_ttft_p95_by_run_s": meas,
           "measured_rule": "median over repeats (SPEC 7.5)" if len(meas) > 1 else "single run",
           "inputs": "calibrated (SPEC 7.5 step 2a)" if cal else "uncalibrated (no calibration available)",
           "predicted": pred, "predicted_uncalibrated": pred_unc,
           "predicted_uncalibrated_ttft_p95_s": pred_unc["ttft_p95_s"]}
    out.update(check(statistics.median(meas), pred["ttft_p95_s"]))
    out["uncalibrated_check"] = check(statistics.median(meas), pred_unc["ttft_p95_s"])
    return out


def _cap_block(res: dict, **extra) -> dict:
    return {"capacity_rps": res["capacity_rps"], "capacity_users": 10 * res["capacity_rps"],
            "bracket_rps": res["bracket_rps"], "note": res["note"], **extra}


def _tier_result(*, tier: str, slo: metrics.Slo, table: dict, manifest: list, msha: str, rc, cal: dict | None,
                 runs_a: dict, runs_b: dict, b_exp: str, b_n: int, b_seed: int, structure_passed: bool | None,
                 root: Path, log=print) -> dict:
    """Capacity, (ii) end-to-end check, (iii) sensitivity, label and outcome of one SLO tier (SPEC 7.5; v1.4 Tiers:
    same calibration for every tier, each tier with its own (b) run)."""
    from llmserve.workload import traces

    cal_b = calibration_factors({k: v["recs"] for k, v in runs_b.items()}, table) if runs_b else None

    def search(c):
        return search_capacity(table, manifest, msha, n=rc.search.n_requests, seed=rc.search.seed, slo=slo,
                               start_rps=rc.search.start_rps, rel_tol=rc.search.rel_tol, cal=c)

    e2e_a = end_to_end(runs_a, table, slo, cal, rc.validation.a_exp)
    if e2e_a["status"] == "done":
        e2e_a["calibration_source"] = True
        e2e_a["note"] = "(a) is the calibration source, so it is reported but not an independent check"
    e2e_b = end_to_end(runs_b, table, slo, cal, b_exp)

    res = search(cal)
    res_unc = search(None) if cal else res
    res_b = search(cal_b) if cal_b else None
    # (iv) (SPEC 7.5 v1.5): required whenever (ii) fails: every S scaled by the (b) run's overall slowdown
    res_iv, ov = None, None
    if e2e_b["status"] == "done" and not e2e_b["passed"]:
        ov = overall_scale({k: v["recs"] for k, v in runs_b.items()}, table)
        scaled, cal_iv = variant_iv_inputs(table, cal, ov["k_all"])
        res_iv = search_capacity(scaled, manifest, msha, n=rc.search.n_requests, seed=rc.search.seed, slo=slo,
                                 start_rps=rc.search.start_rps, rel_tol=rc.search.rel_tol, cal=cal_iv)
    cap = res["capacity_rps"]
    seeds = list(range(rc.spread.first_seed, rc.spread.first_seed + rc.spread.n_seeds))
    spr = (spread(table, manifest, msha, rate=cap, n=rc.search.n_requests, seeds=seeds, slo=slo, cal=cal)
           if cap > 0 else None)
    caps = [r["capacity_rps"] for r in (res_unc, res_b, res_iv) if r is not None]
    rng_rel = range_rel(cap, caps)
    log(f"[{tier}] replay capacity ({'calibrated' if cal else 'uncalibrated'}) {cap:.5g} req/s = {10 * cap:.4g} "
        f"users, bracket {res['bracket_rps']}; uncalibrated {res_unc['capacity_rps']:.5g}"
        + (f"; (b) factors {res_b['capacity_rps']:.5g}" if res_b else "")
        + (f"; (iv) overall x{ov['k_all']:.4f} {res_iv['capacity_rps']:.5g}" if res_iv else "")
        + (f"; range {rng_rel:.1%}" if rng_rel is not None else ""))

    if cap > 0:  # plan (and predict) run (b) at the rounded capacity; the trace is written so the run can use it
        rate_b = validation_rate(cap)
        h, rows = _trace(manifest, msha, rate_b, b_n, b_seed)
        tpath = traces.write_trace(root / "results" / "traces", h, rows)
        e2e_b["plan"] = {"rate_rps": rate_b, "n_requests": b_n, "seed": b_seed,
                         "trace_id": h["trace_id"], "trace": str(tpath.relative_to(root)),
                         "n_measured": b_n - metrics.warmup_count(b_n),
                         "predicted": replay_rows(rows, table, slo=slo, cal=cal),
                         "predicted_uncalibrated": replay_rows(rows, table, slo=slo),
                         "rounding": f"capacity rounded down to {RATE_RESOLUTION} req/s"}
        if e2e_b["status"] == "done" and e2e_b["trace_id"] != h["trace_id"]:
            e2e_b["warning"] = f"run trace {e2e_b['trace_id']} differs from the planned {h['trace_id']}"
    for name, v in (("a, calibration source", e2e_a), ("b", e2e_b)):
        if v["status"] == "done":
            log(f"[{tier}] end to end ({name}): predicted P95 TTFT {v['predicted_ttft_p95_s']:.3f} s (uncalibrated "
                f"{v['predicted_uncalibrated_ttft_p95_s']:.3f} s) vs measured {v['measured_ttft_p95_s']:.3f} s "
                f"(tolerance {v['tolerance_s']:.3f} s): {'PASS' if v['passed'] else 'FAIL'}")
        else:
            log(f"[{tier}] end to end ({name}): pending (no valid runs in results/{v['exp_id']})"
                + (f"; plan: {e2e_b['plan']['rate_rps']} req/s, trace {e2e_b['plan']['trace_id']}"
                   if name == "b" and "plan" in e2e_b else ""))
    oc = outcome(structure_passed=structure_passed, e2e_b=e2e_b, range_rel=rng_rel)
    log(f"[{tier}] outcome: {oc['outcome']}: {oc['label']}")
    return {
        "slo": {"name": slo.name, "ttft_p95_max_s": slo.ttft_p95_max_s, "tpot_p95_max_s": slo.tpot_p95_max_s},
        "label": oc["label"], "outcome": oc["outcome"], "reportable": oc["reportable"],
        "validated": oc["outcome"] == "validated",
        "per_rate": res["points"],
        "capacity": _cap_block(res, inputs="calibrated" if cal else "uncalibrated",
                               search_rel_tol=rc.search.rel_tol, search_n=rc.search.n_requests,
                               search_seed=rc.search.seed, spread=spr,
                               range_rps=[min([cap, *caps]), max([cap, *caps])], range_rel=rng_rel),
        "capacity_uncalibrated": _cap_block(res_unc),
        "capacity_b_factors": (_cap_block(res_b, factors={"k_S": cal_b["k_S"], "d_F_s": cal_b["d_F_s"],
                                                          "run_ids": cal_b["source_run_ids"],
                                                          "per_run": cal_b["per_run"]})
                               if res_b else None),
        "capacity_b_overall": (_cap_block(res_iv, scale={"k_all": ov["k_all"], "run_ids": ov["source_run_ids"],
                                                         "per_run": ov["per_run"], "rule": ov["rule"],
                                                         "d_F_s": cal["d_F_s"] if cal else 0.0})
                               if res_iv else None),
        "end_to_end": {"a": e2e_a, "b": e2e_b,
                       "rule": "|predicted - measured| <= max(20 % of measured, 0.2 s), calibrated "
                               "inputs; (b) is the independent check (SPEC 7.5 step 3 ii)"},
    }


def run_replay(cfg_path: str | Path, log=print) -> Path:
    """``llmserve replay``: results/<exp_id>/replay.json. Without ``tiers`` in the config this is the v1.3
    strict-only file (P3, fields at the top level). With ``tiers`` (v1.4, ARCH 3.6) capacity, (ii)/(iii), label and
    outcome are given per tier under ``tiers``; inputs, calibration and the (i) structure check (every real run) are
    shared."""
    from llmserve import config
    from llmserve.analysis import aggregate
    from llmserve.workload import fleurs

    cfg_path = Path(cfg_path).resolve()
    root = config.find_root(cfg_path)
    rc = config.load_replay(cfg_path)
    svc_runs = [rd for rd in _valid_runs(root / "results" / rc.service_time_exp)
                if (json.loads((rd / "meta.json").read_text())["config"].get("loadgen") or {}).get("mode")
                == "back_to_back"]
    if len(svc_runs) < 3:
        raise ValueError(f"{rc.service_time_exp}: need >= 3 valid back_to_back runs (SPEC 7.5), found {len(svc_runs)}")
    table = service_table([aggregate.load_requests(rd) for rd in svc_runs])
    mfile = fleurs.manifest_path(root, rc.split)
    manifest, msha = fleurs.load_manifest(mfile), fleurs.sha256_file(mfile)
    if rc.fixed_calibration is not None:
        return _run_fixed(rc, cfg_path, root, svc_runs, table, manifest, msha, log)
    runs_a = _load_runs(root / "results" / rc.validation.a_exp, root)
    v = rc.validation
    tier_cfg = ({t: (b.b_exp, b.b_n_requests, b.b_seed) for t, b in rc.tiers.items()} if rc.tiers
                else {"strict": (v.b_exp, v.b_n_requests, v.b_seed)})
    runs_b = {t: _load_runs(root / "results" / c[0], root) for t, c in tier_cfg.items()}

    # step 2a: idle-start factors from (a) only, shared by every tier; (b)'s own factors only for (iii)
    cal = calibration_factors({k: v["recs"] for k, v in runs_a.items()}, table) if runs_a else None
    if cal:
        cal = {"source_exp": rc.validation.a_exp, **cal}
        log(f"calibration from {rc.validation.a_exp} idle starts: k_S {cal['k_S']:.4f}, "
            f"d_F {cal['d_F_s'] * 1e3:+.1f} ms")

    # step 3 (i): structure check on every real run ((a) and each tier's (b))
    seen: set[str] = set()
    struct_runs = []
    for runs in (runs_a, *runs_b.values()):
        for k, run in runs.items():
            if k not in seen:
                seen.add(k)
                struct_runs.append(structure_check(k, run, table, cal))
    structure = {"status": "done" if struct_runs else "pending", "runs": struct_runs,
                 "passed": all(r["passed"] for r in struct_runs) if struct_runs else None,
                 "rule": "own S_real/F_real replayed vs measured P95 TTFT: |error| <= max(5 % of measured, 0.05 s) "
                         "(SPEC 7.5 step 3 i)"}
    for r in struct_runs:
        log(f"structure (i) {r['run_id']}: own-inputs replay {r['predicted_ttft_p95_s']:.4f} s vs measured "
            f"{r['measured_ttft_p95_s']:.4f} s (tolerance {r['tolerance_s']:.3f} s): "
            f"{'PASS' if r['passed'] else 'FAIL'}")

    tiers = {t: _tier_result(tier=t, slo=metrics.tier_slo(rc.slo, t), table=table, manifest=manifest, msha=msha,
                             rc=rc, cal=cal, runs_a=runs_a, runs_b=runs_b[t], b_exp=c[0], b_n=c[1], b_seed=c[2],
                             structure_passed=structure["passed"], root=root, log=log)
             for t, c in tier_cfg.items()}

    per_sample = [{"sample_id": sid, **row} for sid, row in table.items()]
    from llmserve import runner

    sha, dirty = runner.git_info(root)
    out = {
        "exp_id": rc.exp_id, "method": "trace-replay", "created_utc": datetime.now(UTC).isoformat(),
        "git_commit": sha, "git_dirty": bool(dirty), "git_dirty_paths": dirty,
        "config_path": str(cfg_path.relative_to(root)), "config": rc.model_dump(mode="json"),
    }
    shared = {
        "assumptions": ["FIFO, one request at a time (SPEC 7.5 scope)",
                        "per-sample S, F, TPOT under load equal their back-to-back medians, except that a request "
                        "starting on an idle GPU uses S x k_S and F + d_F (SPEC 7.5 step 2a, v1.3)",
                        "success rate 1.0 (no failures are replayed)",
                        "warm-up excluded from percentiles by the SPEC 7.1 rule, but warm-up requests still queue"],
        "inputs": {"service_time_exp": rc.service_time_exp,
                   "service_time_run_ids": [rd.name for rd in svc_runs],
                   "manifest_sha256": msha, "n_samples": len(table),
                   "per_sample": per_sample,
                   "S_mean_s": statistics.fmean(r["S"] for r in table.values()),
                   "F_mean_s": statistics.fmean(r["F"] for r in table.values())},
        "calibration": cal,
    }
    rule = f"(iii) capacities within +-{RANGE_REL_MAX:.0%} of the calibrated one (SPEC 7.5 Outcomes)"
    if rc.tiers is None:  # v1.3 layout (P3): one tier, fields at the top level
        t = tiers["strict"]
        out.update({"label": t["label"], "outcome": t["outcome"], "reportable": t["reportable"],
                    "validated": t["validated"], **shared, "per_rate": t["per_rate"], "capacity": t["capacity"],
                    "capacity_uncalibrated": t["capacity_uncalibrated"],
                    "capacity_b_factors": t["capacity_b_factors"],
                    "capacity_b_overall": t["capacity_b_overall"],
                    "validation": {"structure": structure, "end_to_end": t["end_to_end"], "capacity_rule": rule}})
    else:
        out.update({**shared, "validation": {"structure": structure, "capacity_rule": rule},
                    "tiers": tiers,
                    "tier_note": "strict is the headline tier; relaxed is never the headline (SPEC 5.3 v1.4)"})
    p = root / "results" / rc.exp_id / "replay.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    return p


# --- v1.7 (P7-AC0a, ADR-014): fixed factors from an earlier replay, no new validation run --------------------------

FIXED_LABEL = "trace-replay (calibrated; factors from P3 / P4 validation)"


def _source_tier(src: dict, tier: str) -> dict:
    """A tier block of a source replay.json (v1.4 layout), or the v1.3 top-level fields for strict."""
    if "tiers" in src:
        return src["tiers"].get(tier) or {}
    return src if tier == "strict" else {}


def _run_fixed(rc, cfg_path: Path, root: Path, svc_runs: list[Path], table: dict, manifest: list, msha: str,
               log=print) -> Path:
    """The baseline's capacity on a new card from new service-time runs (SPEC 7.5 step 1) and the step-2a factors of
    an earlier replay, at the tiers asked. Calibrated = those factors; uncalibrated alongside (SPEC 7.5). For
    sensitivity, the source tier's own (b)-run factors and (iv) overall scale are replayed on the new table as well
    (both were measured on another card against another table: indicative only). No structure check (i): this
    session has no open-loop baseline run."""
    from llmserve import runner

    fc = rc.fixed_calibration
    src_path = root / "results" / fc.source_replay_exp / "replay.json"
    src = json.loads(src_path.read_text())
    sc = src["calibration"]
    cal = {"k_S": sc["k_S"], "d_F_s": sc["d_F_s"], "fixed_from": fc.source_replay_exp,
           "source_exp": sc.get("source_exp"), "source_run_ids": sc.get("source_run_ids"),
           "rule": "the step-2a idle-start factors of the source replay, applied unchanged to this session's "
                   "service-time table (P7-AC0a)"}
    log(f"fixed calibration from {fc.source_replay_exp} (source {cal['source_exp']}): k_S {cal['k_S']:.4f}, "
        f"d_F {cal['d_F_s'] * 1e3:+.1f} ms")

    def search(tbl, slo, c):
        return search_capacity(tbl, manifest, msha, n=rc.search.n_requests, seed=rc.search.seed, slo=slo,
                               start_rps=rc.search.start_rps, rel_tol=rc.search.rel_tol, cal=c)

    tiers = {}
    seeds = list(range(rc.spread.first_seed, rc.spread.first_seed + rc.spread.n_seeds))
    for tier in fc.tiers:
        slo = metrics.tier_slo(rc.slo, tier)
        res, res_unc = search(table, slo, cal), search(table, slo, None)
        cap = res["capacity_rps"]
        st = _source_tier(src, tier)
        bf = ((st.get("capacity_b_factors") or {}).get("factors"))
        res_b = search(table, slo, {"k_S": bf["k_S"], "d_F_s": bf["d_F_s"]}) if bf else None
        ov = (st.get("capacity_b_overall") or {}).get("scale")
        res_iv = None
        if ov:
            scaled, cal_iv = variant_iv_inputs(table, cal, ov["k_all"])
            res_iv = search(scaled, slo, cal_iv)
        spr = (spread(table, manifest, msha, rate=cap, n=rc.search.n_requests, seeds=seeds, slo=slo, cal=cal)
               if cap > 0 else None)
        caps = [r["capacity_rps"] for r in (res_unc, res_b, res_iv) if r is not None]
        rng = range_rel(cap, caps)
        log(f"[{tier}] fixed-factor replay {cap:.5g} req/s = {10 * cap:.4g} users; uncalibrated "
            f"{res_unc['capacity_rps']:.5g}" + (f"; source (b) factors {res_b['capacity_rps']:.5g}" if res_b else "")
            + (f"; source (iv) x{ov['k_all']:.4f} {res_iv['capacity_rps']:.5g}" if res_iv else ""))
        tiers[tier] = {
            "slo": {"name": slo.name, "ttft_p95_max_s": slo.ttft_p95_max_s, "tpot_p95_max_s": slo.tpot_p95_max_s},
            "label": FIXED_LABEL, "outcome": "fixed-factors", "reportable": True, "validated": False,
            "per_rate": res["points"],
            "capacity": _cap_block(res, inputs="calibrated (fixed factors)", search_rel_tol=rc.search.rel_tol,
                                   search_n=rc.search.n_requests, search_seed=rc.search.seed, spread=spr,
                                   range_rps=[min([cap, *caps]), max([cap, *caps])], range_rel=rng),
            "capacity_uncalibrated": _cap_block(res_unc),
            "capacity_b_factors": (_cap_block(res_b, factors={**bf, "source": fc.source_replay_exp,
                                                               "note": "the source (b) run's idle-start factors "
                                                                       "(another card): sensitivity only"})
                                   if res_b else None),
            "capacity_b_overall": (_cap_block(res_iv, scale={**ov, "source": fc.source_replay_exp,
                                                              "note": "the source (b) run's overall slowdown "
                                                                      "(another card): sensitivity only"})
                                   if res_iv else None),
            "source_capacity_rps": (st.get("capacity") or {}).get("capacity_rps"),
        }
    sha, dirty = runner.git_info(root)
    out = {
        "exp_id": rc.exp_id, "method": "trace-replay", "created_utc": datetime.now(UTC).isoformat(),
        "git_commit": sha, "git_dirty": bool(dirty), "git_dirty_paths": dirty,
        "config_path": str(cfg_path.relative_to(root)), "config": rc.model_dump(mode="json"),
        "assumptions": ["FIFO, one request at a time (SPEC 7.5 scope)",
                        "per-sample S, F, TPOT under load equal this session's back-to-back medians, except that a "
                        "request starting on an idle GPU uses S x k_S and F + d_F with the FIXED factors of the "
                        "source replay (P7-AC0a)",
                        "success rate 1.0 (no failures are replayed)",
                        "warm-up excluded from percentiles by the SPEC 7.1 rule, but warm-up requests still queue"],
        "inputs": {"service_time_exp": rc.service_time_exp, "service_time_run_ids": [rd.name for rd in svc_runs],
                   "manifest_sha256": msha, "n_samples": len(table),
                   "per_sample": [{"sample_id": sid, **row} for sid, row in table.items()],
                   "S_mean_s": statistics.fmean(r["S"] for r in table.values()),
                   "F_mean_s": statistics.fmean(r["F"] for r in table.values())},
        "calibration": cal,
        "validation": {"structure": {"status": "not applicable",
                                     "note": "P7-AC0a: no new validation run; the method was validated in P3 "
                                             "(strict) and P4 (relaxed), whose results are cited"}},
        "tiers": tiers,
        "tier_note": "strict is the headline tier; relaxed is never the headline (SPEC 5.3 v1.4)",
    }
    p = root / "results" / rc.exp_id / "replay.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    return p
