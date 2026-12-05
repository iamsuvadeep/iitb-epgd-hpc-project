"""Metric maths (SPEC §5). Pure functions over request records (ARCH §3.5); no I/O.

Conventions
- Timestamps are client-side ``time.perf_counter_ns()`` values (ARCH §4). Outputs are in seconds (``*_s``) except
  send lag, which is in milliseconds because its validity threshold is 10 ms (SPEC §7.1).
- Latency metrics use only *measured* (non-warm-up) requests with ``status == "ok"``.
- Percentiles use linear interpolation between closest ranks (numpy's default), stated so results are reproducible.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

NS_PER_S = 1_000_000_000
NS_PER_MS = 1_000_000

WARMUP_MIN_REQUESTS = 20  # SPEC §7.1
WARMUP_FRACTION = 0.10  # SPEC §7.1
MAX_P99_SEND_LAG_MS = 10.0  # SPEC §7.1
PERCENTILES = (50, 90, 95, 99)  # SPEC §5.2
MAX_NEW_TOKENS = 256  # SPEC §4.3


@dataclass(frozen=True)
class Slo:
    """A latency SLO (SPEC §5.3). Bounds are inclusive."""

    name: str
    ttft_p95_max_s: float
    tpot_p95_max_s: float
    min_success_rate: float = 0.99


TEXT_SLO = Slo("text", ttft_p95_max_s=1.0, tpot_p95_max_s=0.100)
SPEECH_SLO = Slo("speech", ttft_p95_max_s=1.5, tpot_p95_max_s=0.100)
SLOS = {"text": TEXT_SLO, "speech": SPEECH_SLO}
# v1.4 (SPEC 5.3, ADR-011): relaxed text tier for non-interactive translation. Strict stays the headline; speech mode
# keeps only the speech SLO.
TEXT_RELAXED_SLO = Slo("text_relaxed", ttft_p95_max_s=5.0, tpot_p95_max_s=0.100)
RELAXED_SLOS = {"text": TEXT_RELAXED_SLO}
EARLY_STOP_FACTOR = 5.0  # SPEC 7.3: a saturated run may stop once P95 TTFT > 5 x the tier's TTFT bound
TIER_KEYS = {"strict": "slo", "relaxed": "slo_relaxed"}  # summary.json block holding each tier's verdict


def tier_slo(slo_name: str, tier: str) -> Slo:
    """The SLO of a tier: ``strict`` = the mode's SLO (SPEC 5.3), ``relaxed`` = the v1.4 relaxed text tier."""
    if tier == "strict":
        return SLOS[slo_name]
    if tier == "relaxed" and slo_name in RELAXED_SLOS:
        return RELAXED_SLOS[slo_name]
    raise ValueError(f"no {tier!r} tier for SLO {slo_name!r} (SPEC 5.3: speech mode keeps only the speech SLO)")


# --- per-request (SPEC §5.1) ---------------------------------------------------------------------------------

def _ok(r: dict) -> bool:
    return r.get("status") == "ok"


def ttft_s(r: dict) -> float | None:
    """Time to first token = t_first - t_send."""
    if not _ok(r) or r.get("t_first_ns") is None or r.get("t_send_ns") is None:
        return None
    return (r["t_first_ns"] - r["t_send_ns"]) / NS_PER_S


def e2e_s(r: dict) -> float | None:
    """End-to-end latency = t_last - t_send."""
    if not _ok(r) or r.get("t_last_ns") is None or r.get("t_send_ns") is None:
        return None
    return (r["t_last_ns"] - r["t_send_ns"]) / NS_PER_S


def tpot_s(r: dict) -> float | None:
    """Time per output token = (E2E - TTFT) / (n_out - 1), defined for n_out >= 2.

    E2E - TTFT = t_last - t_first, computed in integer ns to avoid rounding twice.
    """
    n = r.get("n_out")
    if not _ok(r) or n is None or n < 2 or r.get("t_first_ns") is None or r.get("t_last_ns") is None:
        return None
    return (r["t_last_ns"] - r["t_first_ns"]) / (n - 1) / NS_PER_S


def itl_s(r: dict) -> list[float]:
    """Inter-chunk latencies: gaps between successive streamed content chunks."""
    if not _ok(r):
        return []
    t = r.get("chunk_times_ns") or []
    return [(b - a) / NS_PER_S for a, b in zip(t, t[1:], strict=False)]


def send_lag_ms(r: dict) -> float | None:
    """Client health: actual minus scheduled send time (SPEC §7.1). Speech requests (P6) are judged on the moment
    the upload *started* (``t_upload_start_ns``): their ``t_send_ns`` is the upload's end (SPEC 5.1 TTFT_speech),
    which includes the transfer of the audio, not client lateness."""
    start = r.get("t_upload_start_ns") or r.get("t_send_ns")
    if start is None or r.get("t_sched_ns") is None:
        return None
    return (start - r["t_sched_ns"]) / NS_PER_MS


# --- percentiles ---------------------------------------------------------------------------------------------

def percentile(values: Sequence[float], q: float) -> float | None:
    """q-th percentile (0..100), linear interpolation; None for no data."""
    if len(values) == 0:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q, method="linear"))


def percentile_summary(values: Sequence[float]) -> dict:
    vals = [float(v) for v in values]
    out: dict = {"n": len(vals), "mean": (sum(vals) / len(vals)) if vals else None}
    for q in PERCENTILES:
        out[f"p{q}"] = percentile(vals, q)
    return out


# --- warm-up (SPEC §7.1) -------------------------------------------------------------------------------------

def warmup_count(n_total: int) -> int:
    """First 20 requests or 10 % of the trace (rounded up), whichever is larger; capped at the trace length."""
    return min(n_total, max(WARMUP_MIN_REQUESTS, math.ceil(WARMUP_FRACTION * n_total)))


def mark_warmup(records: Iterable[dict], n_total: int, n_warmup: int | None = None) -> list[dict]:
    """Copies of the records with ``warmup`` set by *trace index* i (not completion order).

    ``n_warmup`` overrides the SPEC §7.1 rule; only service-time runs use it (SPEC §7.5: exactly 20 dev warm-up
    requests, "the 10 % rule doesn't apply").
    """
    k = warmup_count(n_total) if n_warmup is None else n_warmup
    return [{**r, "warmup": r["i"] < k} for r in records]


# --- output length (SPEC §5.2 / §5.4, v1.2) ------------------------------------------------------------------

def output_length(ok: Sequence[dict]) -> dict:
    """Mean, P50, P95 of n_out over measured successful requests."""
    n = [float(r["n_out"]) for r in ok if r.get("n_out") is not None]
    return {"n": len(n), "mean": (sum(n) / len(n)) if n else None, "p50": percentile(n, 50), "p95": percentile(n, 95)}


def cap_hit(ok: Sequence[dict], max_new_tokens: int = MAX_NEW_TOKENS) -> dict:
    """Fraction of measured successful requests that stopped at ``max_new_tokens`` (SPEC §5.2).

    Rule ``finish_reason`` when every such request carries one (``== "length"``); otherwise the whole run uses rule
    ``n_out`` (``n_out >= max_new_tokens``), so one run never mixes the two rules.
    """
    if ok and all(r.get("finish_reason") is not None for r in ok):
        rule, hits = "finish_reason", sum(1 for r in ok if r["finish_reason"] == "length")
    else:
        rule, hits = "n_out", sum(1 for r in ok if (r.get("n_out") or 0) >= max_new_tokens)
    return {"rate": hits / len(ok) if ok else None, "n": len(ok), "rule": rule, "max_new_tokens": max_new_tokens}


# --- SLO -----------------------------------------------------------------------------------------------------

def request_meets_slo(r: dict, slo: Slo) -> bool:
    """Per-request SLO check used for goodput.

    A request counts if it succeeded, its TTFT <= bound and its TPOT <= bound. A request with n_out < 2 has no
    TPOT (SPEC §5.1) and is judged on TTFT alone.
    """
    t = ttft_s(r)
    if t is None or t > slo.ttft_p95_max_s:
        return False
    p = tpot_s(r)
    return p is None or p <= slo.tpot_p95_max_s


def slo_verdict(slo: Slo, *, success_rate: float, ttft_p95_s: float | None, tpot_p95_s: float | None) -> bool:
    """Run-level SLO (SPEC §5.3): P95 TTFT and P95 TPOT within bounds and success rate >= 99 %.

    Missing data (no successful requests, or none with n_out >= 2) never passes.
    """
    if ttft_p95_s is None or tpot_p95_s is None:
        return False
    return (
        success_rate >= slo.min_success_rate
        and ttft_p95_s <= slo.ttft_p95_max_s
        and tpot_p95_s <= slo.tpot_p95_max_s
    )


def slo_block(slo: Slo, *, success_rate: float, ttft_p95_s: float | None, tpot_p95_s: float | None) -> dict:
    """The ``slo`` / ``slo_relaxed`` block of summary.json."""
    return {"name": slo.name, "ttft_p95_max_s": slo.ttft_p95_max_s, "tpot_p95_max_s": slo.tpot_p95_max_s,
            "min_success_rate": slo.min_success_rate, "ttft_p95_s": ttft_p95_s, "tpot_p95_s": tpot_p95_s,
            "success_rate": success_rate,
            "meets": slo_verdict(slo, success_rate=success_rate, ttft_p95_s=ttft_p95_s, tpot_p95_s=tpot_p95_s)}


def apply_early_stop(summary: dict, bound_s: float | None) -> dict:
    """Mark a run that the load generator stopped as saturated (SPEC 7.3), in place.

    - It fails the tier it was stopped for, and the strict tier (its P95 TTFT provably exceeds ``bound_s`` >= 1 s).
    - v1.4: "a run stopped at the strict bound (5 x 1.0 s) has a strict verdict only". The relaxed verdict is kept
      (as a fail) only when the run was stopped at the relaxed bound (5 x 5.0 s) or higher; otherwise, or when the
      bound is unknown, ``slo_relaxed`` becomes null (not judged)."""
    summary["early_stopped"] = True
    summary["slo"]["meets"] = False
    rel = summary.get("slo_relaxed")
    if rel is not None:
        if bound_s is not None and bound_s >= EARLY_STOP_FACTOR * rel["ttft_p95_max_s"] - 1e-9:
            rel["meets"] = False
        else:
            summary["slo_relaxed"] = None
    return summary


# --- drift (SPEC 7.1 v1.6, ARCH 3.2) ----------------------------------------------------------------------------

def _half(recs: Sequence[dict]) -> dict:
    ok = [r for r in recs if _ok(r)]
    return {"n": len(recs),
            "ttft_p95_s": percentile([v for v in map(ttft_s, ok) if v is not None], 95),
            "tpot_p95_s": percentile([v for v in map(tpot_s, ok) if v is not None], 95)}


def drift(recs: Sequence[dict]) -> dict:
    """Steady-state drift report: the measured requests (warm-up flags already set) split by send time into a first
    and a second half (the odd one goes to the second), with P95 TTFT and P95 TPOT of each half's successful
    requests. Informational, not a gate (SPEC 7.1 v1.6)."""
    measured = sorted((r for r in recs if not r["warmup"] and r.get("t_send_ns") is not None),
                      key=lambda r: r["t_send_ns"])
    k = len(measured) // 2
    return {"split": "by t_send over measured requests", "first_half": _half(measured[:k]),
            "second_half": _half(measured[k:])}


SPEECH_STAGES = ("upload_ms", "asr_gateway_ms", "asr_queue_ms", "asr_compute_ms", "asr_encoder_ms",
                 "gateway_other_ms", "llm_ttft_ms", "decode_ms", "ttft_speech_ms")


def speech_stage_values(r: dict) -> dict:
    """Per-request stage times in ms (P6-AC3), from the client's clock plus the gateway's and ASR server's reports:
    upload = t_send − t_upload_start; ASR as the gateway measured it (``t_asr_ms``) and the ASR server's queue,
    compute and encoder parts; gateway_other = (first event − t_send) − t_asr_ms (multipart parsing, HTTP hops);
    llm_ttft = t_first − first event (prompt → LLM first token, through the gateway); decode = t_last − t_first.
    So TTFT_speech = gateway_other + asr_gateway + llm_ttft, exactly."""
    ns = NS_PER_MS
    t = r.get("asr_timing") or {}
    out = dict.fromkeys(SPEECH_STAGES)
    if r.get("t_upload_start_ns") is not None and r.get("t_send_ns") is not None:
        out["upload_ms"] = (r["t_send_ns"] - r["t_upload_start_ns"]) / ns
    out["asr_gateway_ms"] = r.get("t_asr_ms")
    out["asr_queue_ms"], out["asr_compute_ms"], out["asr_encoder_ms"] = (t.get("queue_ms"), t.get("compute_ms"),
                                                                         t.get("encoder_ms"))
    if r.get("t_asr_event_ns") is not None and r.get("t_send_ns") is not None:
        to_event = (r["t_asr_event_ns"] - r["t_send_ns"]) / ns
        if r.get("t_asr_ms") is not None:
            out["gateway_other_ms"] = to_event - r["t_asr_ms"]
        if r.get("t_first_ns") is not None:
            out["llm_ttft_ms"] = (r["t_first_ns"] - r["t_asr_event_ns"]) / ns
    if r.get("t_first_ns") is not None and r.get("t_last_ns") is not None:
        out["decode_ms"] = (r["t_last_ns"] - r["t_first_ns"]) / ns
    if r.get("t_first_ns") is not None and r.get("t_send_ns") is not None:
        out["ttft_speech_ms"] = (r["t_first_ns"] - r["t_send_ns"]) / ns
    return out


def speech_stages(ok: Sequence[dict]) -> dict:
    """``summary.json → speech``: percentiles of every stage over measured successful requests, the ASR batch sizes
    and the share of P50 TTFT_speech spent in ASR (as the gateway measured it)."""
    vals = [speech_stage_values(r) for r in ok]
    stages = {k: percentile_summary([v[k] for v in vals if v[k] is not None]) for k in SPEECH_STAGES}
    bs = [(r.get("asr_timing") or {}).get("batch_size") for r in ok]
    bs = [b for b in bs if b is not None]
    p50_t, p50_a = stages["ttft_speech_ms"]["p50"], stages["asr_gateway_ms"]["p50"]
    return {"stages_ms": stages, "asr_batch_size_mean": (sum(bs) / len(bs)) if bs else None,
            "asr_share_of_ttft_p50": (p50_a / p50_t) if p50_t and p50_a is not None else None,
            "definitions": speech_stage_values.__doc__.split("(P6-AC3), ")[1].replace("\n", " ")}


TEST_PREFIX = "test-"
LOAD_ID_MARK = "-load-"


def is_test_sample(sample_id: str) -> bool:
    """A joined FLEURS test sample (carries a Hindi reference): ``test-NNNNNN``, not a pool load-only row."""
    return sample_id.startswith(TEST_PREFIX) and LOAD_ID_MARK not in sample_id


# --- run summary (SPEC §5.2) ---------------------------------------------------------------------------------

def summarize(records: Sequence[dict], *, n_total: int, slo: Slo, run_id: str, exp_id: str,
              n_warmup: int | None = None, max_new_tokens: int = MAX_NEW_TOKENS) -> dict:
    """Aggregate one run into the ``summary.json`` structure (validated by ``schema.Summary``).

    - Warm-up is re-derived from the trace index, so a buggy client flag cannot leak warm-up into results.
    - Measurement window = first measured send -> last measured ``t_last``.
    - Send lag is computed over *all* records (warm-up included): it checks the client, not the server.
    - ``n_warmup``: explicit warm-up count (service-time runs only, see ``mark_warmup``).
    - v1.4: ``slo`` is the strict (headline) verdict; ``slo_relaxed`` the relaxed text tier (null in speech mode).
      Goodput counts requests meeting the strict SLO.
    """
    recs = mark_warmup(records, n_total, n_warmup)
    measured = [r for r in recs if not r["warmup"]]
    ok = [r for r in measured if _ok(r)]

    sends = [r["t_send_ns"] for r in measured if r.get("t_send_ns") is not None]
    lasts = [r["t_last_ns"] for r in measured if r.get("t_last_ns") is not None]
    window = (max(lasts) - min(sends)) / NS_PER_S if sends and lasts else 0.0

    def rate(x: float) -> float | None:
        return x / window if window > 0 else None

    ttft = [v for v in map(ttft_s, ok) if v is not None]
    tpot = [v for v in map(tpot_s, ok) if v is not None]
    e2e = [v for v in map(e2e_s, ok) if v is not None]
    itl = [g for r in ok for g in itl_s(r)]
    latency = {
        "ttft_s": percentile_summary(ttft),
        "tpot_s": percentile_summary(tpot),
        "e2e_s": percentile_summary(e2e),
        "itl_s": percentile_summary(itl),
    }

    success_rate = len(ok) / len(measured) if measured else 0.0
    ttft_p95, tpot_p95 = latency["ttft_s"]["p95"], latency["tpot_s"]["p95"]

    lags = [v for v in map(send_lag_ms, recs) if v is not None]
    lag_p99 = percentile(lags, 99)

    out = {
        "run_id": run_id,
        "exp_id": exp_id,
        "n_requests_total": n_total,
        "n_records": len(recs),
        "n_warmup_excluded": sum(1 for r in recs if r["warmup"]),
        "n_measured": len(measured),
        "n_ok": len(ok),
        "success_rate": success_rate,
        "window_s": window,
        "achieved_rps": rate(len(ok)),
        "output_tokens_per_s": rate(sum(r.get("n_out") or 0 for r in ok)),
        "goodput_rps": rate(sum(1 for r in ok if request_meets_slo(r, slo))),
        "latency": latency,
        "output_len": output_length(ok),
        "cap_hit": cap_hit(ok, max_new_tokens),
        "slo": slo_block(slo, success_rate=success_rate, ttft_p95_s=ttft_p95, tpot_p95_s=tpot_p95),
        "slo_relaxed": (slo_block(RELAXED_SLOS[slo.name], success_rate=success_rate, ttft_p95_s=ttft_p95,
                                  tpot_p95_s=tpot_p95) if slo.name in RELAXED_SLOS else None),
        "send_lag_ms": {
            "n": len(lags),
            "p50": percentile(lags, 50),
            "p99": lag_p99,
            "max": max(lags) if lags else None,
            "threshold_p99": MAX_P99_SEND_LAG_MS,
            "valid": lag_p99 is not None and lag_p99 <= MAX_P99_SEND_LAG_MS,
        },
        "drift": drift(recs),  # v1.6 (ARCH 3.2)
    }
    if any(r.get("t_upload_start_ns") is not None for r in measured):  # speech mode (P6-AC3)
        out["speech"] = speech_stages(ok)
    if any(not is_test_sample(r["sample_id"]) for r in measured):  # a load-pool trace (SPEC 4.1 v1.6)
        ok_test = [r for r in ok if is_test_sample(r["sample_id"])]
        out["test_subset"] = {"n": len(ok_test), "note": "measured successful requests on test samples (the ones "
                              "with a Hindi reference), for comparison with the P3 reference (SPEC 4.1, 5.4)",
                              "output_len": output_length(ok_test), "cap_hit": cap_hit(ok_test, max_new_tokens)}
    return out
