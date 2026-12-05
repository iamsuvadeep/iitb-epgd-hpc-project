"""Speech-mode analysis (P6): how much of each request's ASR call ran while another request's LLM work was on the
GPU (co-location interference between the ASR server and vLLM, two processes time-slicing one T4).

Everything is computed on the client's clock from ``requests.jsonl``:
- a request's **ASR compute interval** is [t_asr_event − compute_ms, t_asr_event]: it ends when the gateway's first
  event (which carries the transcript) reaches the client. The few ms of gateway and HTTP hops after the ASR call
  ends are small next to the intervals compared, so the interval is approximate at that scale;
- a request's **LLM activity** is [t_asr_event, t_last]: prompt prefill and decode on vLLM;
- **coverage** of request i = the fraction of i's ASR compute interval covered by the union of every *other*
  request's LLM activity (warm-up requests included: they occupy the GPU too). Only measured, successful requests
  with ASR timing are reported.
"""

from __future__ import annotations

from llmserve.analysis.metrics import percentile

NS = 1e9


def _union_cover(lo: float, hi: float, intervals: list[tuple[float, float]]) -> float:
    """Length of [lo, hi] covered by the union of ``intervals``."""
    clipped = sorted((max(a, lo), min(b, hi)) for a, b in intervals if min(b, hi) > max(a, lo))
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in clipped:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def asr_overlap(records: list[dict]) -> list[dict]:
    """One row per measured successful request with ASR timing: i, compute/encoder/queue ms, coverage (0..1)."""
    ok = [r for r in records if r.get("status") == "ok" and r.get("t_asr_event_ns") and r.get("asr_timing")
          and r.get("t_last_ns")]
    llm = {r["i"]: (r["t_asr_event_ns"] / NS, r["t_last_ns"] / NS) for r in ok}
    rows = []
    for r in ok:
        if r.get("warmup"):
            continue
        t = r["asr_timing"]
        end = r["t_asr_event_ns"] / NS
        start = end - t["compute_ms"] / 1e3
        others = [iv for j, iv in llm.items() if j != r["i"]]
        cov = _union_cover(start, end, others) / (end - start) if end > start else 0.0
        rows.append({"i": r["i"], "compute_ms": t["compute_ms"], "encoder_ms": t.get("encoder_ms"),
                     "queue_ms": t.get("queue_ms"), "batch_size": t.get("batch_size"), "coverage": cov})
    return rows


def _stats(xs: list[float]) -> dict:
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"p50": None, "p95": None}
    return {"p50": percentile(xs, 50), "p95": percentile(xs, 95)}


def overlap_split(rows: list[dict], threshold: float = 0.0) -> dict:
    """ASR compute and encoder time for requests whose ASR call ran alone (coverage ≤ threshold) vs overlapped by
    another request's LLM work (coverage > threshold); also the share of requests overlapped."""
    out = {}
    for name, sel in (("alone", [r for r in rows if r["coverage"] <= threshold]),
                      ("overlapped", [r for r in rows if r["coverage"] > threshold])):
        out[name] = {"n": len(sel), "compute_ms": _stats([r["compute_ms"] for r in sel]),
                     "encoder_ms": _stats([r["encoder_ms"] for r in sel]),
                     "queue_ms": _stats([r["queue_ms"] for r in sel]),
                     "coverage_mean": sum(r["coverage"] for r in sel) / len(sel) if sel else None}
    out["n"] = len(rows)
    out["overlapped_share"] = out["overlapped"]["n"] / len(rows) if rows else None
    out["threshold"] = threshold
    return out
