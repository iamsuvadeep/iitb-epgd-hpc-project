"""GPU-trace analysis (SPEC §8.2, P3-AC5, P4-AC6): HTA temporal + idle breakdown, plus our own kernel busy/idle summary
and a per-step breakdown.

Input: the ``torch.profiler`` Chrome traces a profiled run writes to ``results/<exp>/<run_id>/traces/`` (gitignored).
Output: small CSV/JSON summaries in ``results/<exp>/<run_id>/hta/`` (committed, ARCH §3.4).

**HTA** (HolisticTraceAnalysis, Meta) reads the trace and reports, per GPU rank:
- *temporal breakdown*: of the trace's GPU time span, how much is **compute** (kernels doing math), **non-compute**
  (memcpy/memset, communication) and **idle** (no kernel running);
- *idle breakdown*: why the GPU was idle: **host wait** (the CPU had not enqueued work yet: Python, the framework,
  launch overhead), **kernel wait** (short gaps between back-to-back kernels) or **other**;
- *kernel breakdown*: time per kernel type and per kernel.
HTA needs a trace that contains GPU kernels; a CPU-only trace (M1) makes it fail. ``analyze_run_traces`` records any
HTA error in ``hta/error.txt`` instead of failing the run.

**Own summary** (``kernel_busy``): an independent cross-check computed directly from the trace events, needing no
HTA: the union of GPU activity intervals (kernels, memcpy, memset) over the GPU span gives the busy fraction; the
number of kernels per decode step and the CPU time spent in ``cudaLaunchKernel`` show whether the host can keep the
GPU fed. Batch-1 decode of a 3B model launches hundreds of small kernels per token, so this matters.

**Per-step breakdown** (``step_breakdown``, P4): the servers tick the profiler once per model call (``ProfilerStep#k``
= one prefill or one decode step). For each step: its GPU span, the kernel time per category (weight GEMMs,
attention, copies, KV-cache concatenation, other), the GPU idle time inside the step, the number of kernels, and the
batch shape from the step's first ``aten::linear`` input ([B, tokens per row, hidden]: 1 token = decode). This tells
which part of a step grows with the batch size. Written to ``hta/step_breakdown.csv``, so the analysis never needs
the (uncommitted) trace.

**Per-forward breakdown for vLLM** (``vllm_forward_breakdown``, P5): vLLM's traces carry no ProfilerStep markers, but
every forward pass of the Llama model starts with exactly one plain ``rms_norm_kernel`` (the first layer's input norm;
later norms are ``fused_add_rms_norm``), whose grid[0] is the number of tokens in the forward. A forward containing
``paged_attention`` kernels runs decodes (grid[1] = decode rows, padded to the CUDA-graph batch size in pure-decode
steps); one containing ``_fwd_kernel`` (prefix-prefill attention) runs a prefill (grid[0] = sequences). So each forward
is a decode step, a prefill-only step (what stalls every running decode without chunked prefill) or a mixed step
(chunked prefill). The embedding gather just before each ``rms_norm_kernel`` counts towards the previous forward (a
few µs). Written to ``hta/forward_breakdown.csv``.

**Communication share (P7-AC3, H6).** In a tensor-parallel (TP=2) trace each rank's forward also runs all-reduce
kernels: NCCL's (``ncclDevKernel_AllReduce…`` / ``ncclKernel_AllReduce…``) or vLLM's custom all-reduce
(``cross_device_reduce…``, only where the GPUs have P2P). They are counted as ``comm_us`` / ``n_comm`` per forward.
``comm_share`` summarises, per rank and forward kind, the median communication time, the median forward span and
their ratio, and the share of all forward time. Caveat: an NCCL kernel starts when its own rank reaches it and ends
when the data from the other rank has arrived, so its duration includes waiting for the slower rank. The share is
therefore "time the GPU spent in all-reduce kernels" (an upper bound on pure transfer time); the all-reduce
microbenchmark (``profiling/allreduce.py``) gives the transfer cost alone. Written to ``hta/comm_share.json``.
"""

from __future__ import annotations

import gzip
import json
from collections import defaultdict
from pathlib import Path

GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}


def load_trace(path: str | Path) -> dict:
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt") as f:
        return json.load(f)


def trace_files(trace_dir: str | Path) -> list[Path]:
    d = Path(trace_dir)
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.name.endswith((".json", ".json.gz")))


def wait_for_trace_export(trace_dir: str | Path, *, n_expected: int, settle_s: float = 15.0,
                          timeout_s: float = 1200.0, poll_s: float = 1.0) -> dict:
    """Wait until ``n_expected`` trace files exist in ``trace_dir`` and none has changed size for ``settle_s``.

    Why (p7d): vLLM 0.7.3's ``/stop_profile`` is a one-way message to the engine. The API answers at once, and each
    worker exports its trace afterwards (one file per tensor-parallel rank). The runner stopped the server ~1 s later
    and every trace was lost. Returns ``{complete, files, sizes, wait_s, error}``; on timeout ``complete`` is False and
    ``error`` says how many files were seen."""
    import time

    t0 = time.perf_counter()
    last: dict[str, int] = {}
    stable_since = None
    while True:
        files = trace_files(trace_dir)
        sizes = {f.name: f.stat().st_size for f in files}
        now = time.perf_counter()
        if sizes != last:
            last, stable_since = sizes, now
        if len(sizes) >= n_expected and now - stable_since >= settle_s:
            return {"complete": True, "files": sorted(sizes), "sizes": sizes, "wait_s": now - t0, "error": None}
        if now - t0 >= timeout_s:
            return {"complete": False, "files": sorted(sizes), "sizes": sizes, "wait_s": now - t0,
                    "error": f"trace export: {len(sizes)} of {n_expected} trace files settled within {timeout_s:.0f} s"}
        time.sleep(poll_s)


def _union(intervals: list[tuple[float, float]]) -> float:
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def kernel_busy(trace: dict, top: int = 15) -> dict:
    """Busy/idle of the GPU over its active span, from raw trace events (times in µs, as in Chrome traces)."""
    ev = [e for e in trace.get("traceEvents", []) if e.get("ph") == "X" and "dur" in e]
    gpu = [e for e in ev if e.get("cat") in GPU_CATS]
    if not gpu:
        return {"has_gpu_events": False, "n_events": len(ev)}
    iv = [(float(e["ts"]), float(e["ts"]) + float(e["dur"])) for e in gpu]
    span = max(e for _, e in iv) - min(s for s, _ in iv)
    busy = _union(iv)
    by_cat = defaultdict(float)
    by_name: dict[str, list[float]] = defaultdict(list)
    for e in gpu:
        by_cat[e["cat"]] += float(e["dur"])
        if e["cat"] == "kernel":
            by_name[e["name"]].append(float(e["dur"]))
    kernels = [e for e in gpu if e["cat"] == "kernel"]
    launches = [e for e in ev if e.get("cat") == "cuda_runtime" and e.get("name") in (
        "cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel")]
    gaps = sorted(b[0] - a[1] for a, b in zip(sorted(iv), sorted(iv)[1:], strict=False) if b[0] > a[1])
    tops = sorted(by_name.items(), key=lambda kv: -sum(kv[1]))[:top]
    return {
        "has_gpu_events": True,
        "gpu_span_us": span, "gpu_busy_us": busy, "gpu_idle_us": span - busy,
        "busy_frac": busy / span if span > 0 else None,
        "time_by_category_us": dict(by_cat),
        "n_kernels": len(kernels),
        "kernel_dur_us_mean": sum(float(e["dur"]) for e in kernels) / len(kernels) if kernels else None,
        "kernel_dur_us_median": sorted(float(e["dur"]) for e in kernels)[len(kernels) // 2] if kernels else None,
        "n_gaps": len(gaps), "gap_us_median": gaps[len(gaps) // 2] if gaps else None,
        "gap_us_total": sum(gaps),
        "n_kernel_launch_calls": len(launches),
        "launch_cpu_us_total": sum(float(e["dur"]) for e in launches),
        "launch_cpu_us_mean": sum(float(e["dur"]) for e in launches) / len(launches) if launches else None,
        "top_kernels": [{"name": n[:200], "count": len(d), "total_us": sum(d), "share_of_busy": sum(d) / busy}
                        for n, d in tops],
        "convention": "times in microseconds; span = first GPU event start to last GPU event end; busy = union of "
                      "kernel/memcpy/memset intervals",
    }


def _merged(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(a, b) for a, b in out]


def _clip(merged: list[tuple[float, float]], lo: float, hi: float) -> list[tuple[float, float]]:
    return [(max(a, lo), min(b, hi)) for a, b in merged if min(b, hi) > max(a, lo)]


def _intersection(x: list[tuple[float, float]], y: list[tuple[float, float]]) -> float:
    i = j = 0
    tot = 0.0
    while i < len(x) and j < len(y):
        a, b = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if b > a:
            tot += b - a
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return tot


def _gpu_intervals(trace: dict) -> list[tuple[float, float]]:
    return [(float(e["ts"]), float(e["ts"]) + float(e["dur"])) for e in trace.get("traceEvents", [])
            if e.get("ph") == "X" and e.get("cat") in GPU_CATS and "dur" in e]


def two_process_busy(trace_a: dict, trace_b: dict) -> dict:
    """GPU busy time of two processes that share one GPU, each from its own profiler trace (P6, H7: vLLM and the
    ASR server). Both traces must use the same clock (Kineto on one machine: equal ``baseTimeNanoseconds``).

    Per process: its window (first GPU event start to last GPU event end) and the union of its kernel/memcpy/memset
    intervals in it. In the windows' common part (if any): each process's busy time, the time both report a GPU
    event at once (``both_us``), each process alone, and idle. Without MPS two processes' contexts time-slice the GPU
    and never run kernels at the same instant, so ``both_us`` > 0 means a recorded kernel duration includes time in
    which the other process held the GPU: per-process busy time is then an upper bound on its real GPU time.
    Times in µs."""
    out: dict = {}
    m = {}
    for key, tr in (("a", trace_a), ("b", trace_b)):
        mg = _merged(_gpu_intervals(tr))
        if not mg:
            raise ValueError(f"trace {key} has no GPU events")
        lo, hi = mg[0][0], max(e for _, e in mg)
        busy = sum(e - s for s, e in mg)
        m[key] = (mg, lo, hi)
        out[key] = {"window_start_us": lo, "window_us": hi - lo, "busy_us": busy,
                    "busy_frac": busy / (hi - lo) if hi > lo else None}
    (ma, la, ha), (mb, lb, hb) = m["a"], m["b"]
    lo, hi = max(la, lb), min(ha, hb)
    if hi <= lo:
        out["common"] = None
        out["gap_us"] = lo - hi
        return out
    ca, cb = _clip(ma, lo, hi), _clip(mb, lo, hi)
    a_busy, b_busy = sum(e - s for s, e in ca), sum(e - s for s, e in cb)
    both = _intersection(ca, cb)
    out["common"] = {"start_us": lo, "window_us": hi - lo, "a_busy_us": a_busy, "b_busy_us": b_busy,
                     "both_us": both, "a_only_us": a_busy - both, "b_only_us": b_busy - both,
                     "idle_us": (hi - lo) - (a_busy + b_busy - both)}
    out["gap_us"] = None
    return out


STEP_FIELDS = ["step", "kind", "batch", "tokens_per_row", "gpu_span_us", "busy_us", "idle_us", "n_kernels",
               "gemm_us", "attn_us", "copy_us", "cat_us", "other_us"]


def kernel_category(name: str) -> str:
    """gemm (weight matmuls) | attn (fused attention) | copy (direct copies: GQA key/value expansion, contiguous) |
    cat (KV-cache concatenation) | other (norms, rotary, activations, sampling)."""
    if "gemm" in name or "gemv" in name:
        return "gemm"
    if "fmha" in name or "Attention" in name or "flash" in name:
        return "attn"
    if "CatArray" in name:
        return "cat"
    if "direct_copy" in name:
        return "copy"
    return "other"


def step_breakdown(trace: dict) -> list[dict]:
    """One row per ``ProfilerStep#k`` (module docstring). Kernels are assigned to the step whose GPU annotation span
    contains their start; ``busy_us`` is their summed duration (kernels on one stream do not overlap)."""
    ev = trace.get("traceEvents", [])
    ks = sorted((e for e in ev if e.get("cat") == "kernel" and "dur" in e), key=lambda e: e["ts"])
    gsteps = sorted((e for e in ev if e.get("cat") == "gpu_user_annotation"
                     and str(e.get("name", "")).startswith("ProfilerStep#")), key=lambda e: e["ts"])
    csteps = {e["name"]: e for e in ev if e.get("cat") == "user_annotation"
              and str(e.get("name", "")).startswith("ProfilerStep#")}
    lin = sorted((e for e in ev if e.get("cat") == "cpu_op" and e.get("name") == "aten::linear"
                  and "Input Dims" in e.get("args", {})), key=lambda e: e["ts"])
    rows, i, li = [], 0, 0
    for g in gsteps:
        t0, t1 = float(g["ts"]), float(g["ts"]) + float(g["dur"])
        while i < len(ks) and ks[i]["ts"] < t0:
            i += 1
        acc, n = dict.fromkeys(("gemm", "attn", "copy", "cat", "other"), 0.0), 0
        while i < len(ks) and ks[i]["ts"] < t1:
            acc[kernel_category(ks[i]["name"])] += float(ks[i]["dur"])
            n += 1
            i += 1
        b = tok = None
        c = csteps.get(g["name"])
        if c is not None:
            while li < len(lin) and lin[li]["ts"] < c["ts"]:
                li += 1
            if li < len(lin) and lin[li]["ts"] <= c["ts"] + c["dur"]:
                dims = lin[li]["args"]["Input Dims"][0]
                b, tok = (dims[0], dims[1]) if len(dims) == 3 else (dims[0], 1)
        busy = sum(acc.values())
        rows.append({"step": g["name"], "kind": None if tok is None else ("decode" if tok == 1 else "prefill"),
                     "batch": b, "tokens_per_row": tok, "gpu_span_us": t1 - t0, "busy_us": busy,
                     "idle_us": t1 - t0 - busy, "n_kernels": n, **{f"{k}_us": v for k, v in acc.items()}})
    return rows


def write_step_breakdown(rows: list[dict], path: Path) -> None:
    import csv

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=STEP_FIELDS)
        w.writeheader()
        w.writerows(rows)


FORWARD_FIELDS = ["forward", "kind", "n_tokens", "decode_rows", "prefill_seqs", "t_start_us", "gpu_span_us", "busy_us",
                  "idle_us", "n_kernels", "gemm_us", "attn_us", "other_us", "comm_us", "n_comm", "rank"]


def _is_comm(name: str) -> bool:
    n = name.lower()
    return "nccl" in n or "cross_device_reduce" in n or "allreduce" in n or "all_reduce" in n


def _vllm_category(name: str) -> str:
    if _is_comm(name):  # P7: NCCL or vLLM's custom all-reduce (TP)
        return "comm"
    if "gemm" in name or "gemv" in name:  # FP16 cuBLAS GEMMs, the AWQ GEMM, the logits GEMV
        return "gemm"
    if "paged_attention" in name or name == "_fwd_kernel":
        return "attn"
    return "other"


def vllm_forward_breakdown(trace: dict) -> list[dict]:
    """One row per complete vLLM forward pass (module docstring); [] for traces without vLLM's kernels. The span of a
    forward runs from its ``rms_norm_kernel`` to the next one, so the last (possibly truncated) forward is dropped, as
    are kernels before the first forward."""
    ks = sorted((e for e in trace.get("traceEvents", []) if e.get("cat") == "kernel" and "dur" in e),
                key=lambda e: e["ts"])

    def opens(e):
        n = str(e.get("name", ""))
        return "rms_norm_kernel" in n and "fused_add" not in n

    starts = [i for i, e in enumerate(ks) if opens(e)]
    if not any("paged_attention" in str(e.get("name", "")) or e.get("name") == "_fwd_kernel" for e in ks):
        return []
    rows = []
    for f, (a, b) in enumerate(zip(starts, starts[1:], strict=False)):
        acc, rows_dec, pre, n, n_comm = {"gemm": 0.0, "attn": 0.0, "comm": 0.0, "other": 0.0}, 0, 0, 0, 0
        for e in ks[a:b]:
            name = str(e["name"])
            cat = _vllm_category(name)
            acc[cat] += float(e["dur"])
            n_comm += cat == "comm"
            n += 1
            grid = (e.get("args") or {}).get("grid") or [0, 0, 0]
            if "paged_attention" in name and not rows_dec:
                rows_dec = int(grid[1])
            if name == "_fwd_kernel" and not pre:
                pre = int(grid[0])
        span = float(ks[b]["ts"]) - float(ks[a]["ts"])
        busy = sum(acc.values())
        kind = "mixed" if rows_dec and pre else ("decode" if rows_dec else ("prefill" if pre else "other"))
        rows.append({"forward": f, "kind": kind, "n_tokens": int(((ks[a].get("args") or {}).get("grid") or [0])[0]),
                     "decode_rows": rows_dec, "prefill_seqs": pre, "t_start_us": float(ks[a]["ts"]),
                     "gpu_span_us": span, "busy_us": busy, "idle_us": span - busy, "n_kernels": n,
                     "n_comm": n_comm, **{f"{k}_us": v for k, v in acc.items()}})
    return rows


def comm_share(rows: list[dict]) -> dict:
    """Per rank (``rows[i]["rank"]``) and forward kind: medians of all-reduce time, forward span and their ratio,
    all-reduces per forward, and the share of all forward span spent in all-reduce kernels (module docstring)."""
    import statistics

    out: dict = {"ranks": sorted({r["rank"] for r in rows}), "per_rank": {},
                 "rule": "comm = NCCL / custom all-reduce kernel time inside each forward (includes waiting for the "
                         "other rank); share = comm / forward GPU span"}
    for rank in out["ranks"]:
        out["per_rank"][rank] = {}
        for kind in ("decode", "mixed", "prefill"):
            rs = [r for r in rows if r["rank"] == rank and r["kind"] == kind]
            if not rs:
                continue
            span = sum(r["gpu_span_us"] for r in rs)
            out["per_rank"][rank][kind] = {
                "n": len(rs),
                "comm_us_median": statistics.median(r["comm_us"] for r in rs),
                "span_us_median": statistics.median(r["gpu_span_us"] for r in rs),
                "share_median": statistics.median(r["comm_us"] / r["gpu_span_us"] for r in rs if r["gpu_span_us"]),
                "share_of_total": sum(r["comm_us"] for r in rs) / span if span else None,
                "all_reduces_per_forward_median": statistics.median(r["n_comm"] for r in rs),
                "decode_rows_median": statistics.median(r["decode_rows"] for r in rs)}
    return out


def write_forward_breakdown(rows: list[dict], path: Path) -> None:
    import csv

    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FORWARD_FIELDS)
        w.writeheader()
        w.writerows(rows)


def run_hta(trace_dir: str | Path, out_dir: str | Path) -> dict:
    """HTA temporal, idle and kernel breakdowns -> CSVs in ``out_dir``. Raises if HTA is missing or fails."""
    from hta.trace_analysis import TraceAnalysis

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ta = TraceAnalysis(trace_dir=str(trace_dir))
    temporal = ta.get_temporal_breakdown(visualize=False)
    idle, idle_stats = ta.get_idle_time_breakdown(visualize=False, show_idle_interval_stats=True)
    ktype, kern = ta.get_gpu_kernel_breakdown(visualize=False)
    temporal.to_csv(out / "temporal_breakdown.csv", index=False)
    idle.to_csv(out / "idle_time_breakdown.csv", index=False)
    if idle_stats is not None:
        idle_stats.to_csv(out / "idle_interval_stats.csv")
    ktype.to_csv(out / "kernel_type_breakdown.csv", index=False)
    kern.to_csv(out / "kernel_breakdown.csv", index=False)
    return {"temporal": temporal.to_dict(orient="records"), "idle": idle.to_dict(orient="records"),
            "kernel_type": ktype.to_dict(orient="records")}


def hta_version() -> str | None:
    import importlib.metadata as md

    try:
        return md.version("HolisticTraceAnalysis")
    except md.PackageNotFoundError:
        return None


def analyze_run_traces(run_dir: str | Path, *, use_hta: bool = True) -> dict | None:
    """Analyse ``<run_dir>/traces/*`` into ``<run_dir>/hta/``. Returns a summary, or None if there are no traces.

    HTA reads every trace file of the directory as one rank each; we profile one window per run, so there is one.
    """
    run_dir = Path(run_dir)
    files = trace_files(run_dir / "traces")
    if not files:
        return None
    out = run_dir / "hta"
    out.mkdir(exist_ok=True)
    own, steps, fwd = {}, [], []
    for f in files:
        t = load_trace(f)
        own[f.name] = kernel_busy(t)
        steps += step_breakdown(t)
        fwd += [dict(r, rank=f.name) for r in vllm_forward_breakdown(t)]  # TP=2: one trace file per rank
    (out / "kernel_busy.json").write_text(json.dumps(own, indent=2) + "\n")
    write_step_breakdown(steps, out / "step_breakdown.csv")
    if fwd:
        write_forward_breakdown(fwd, out / "forward_breakdown.csv")
        if any(r["n_comm"] for r in fwd):  # P7-AC3: a tensor-parallel trace
            (out / "comm_share.json").write_text(json.dumps(comm_share(fwd), indent=2) + "\n")
    res = {"trace_files": [f.name for f in files], "kernel_busy": own, "hta": None, "hta_version": hta_version()}
    if use_hta:
        try:
            run_hta(run_dir / "traces", out)
            res["hta"] = "ok"
            (out / "error.txt").unlink(missing_ok=True)
        except Exception as e:  # HTA missing, CPU-only trace, parser error: keep the own summary
            res["hta"] = f"error: {type(e).__name__}: {e}"[:500]
            (out / "error.txt").write_text(res["hta"] + "\n")
    (out / "summary.json").write_text(json.dumps({k: v for k, v in res.items() if k != "kernel_busy"}, indent=2)
                                      + "\n")
    return res
