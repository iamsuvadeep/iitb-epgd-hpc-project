"""GPU-trace analysis (P3-AC5): own busy/idle summary on a hand-made trace; HTA on the same trace if installed."""

import gzip
import json

import pytest

from llmserve.profiling import trace_analysis as ta


def synthetic_trace() -> dict:
    """A tiny Kineto-style trace: 3 CPU launches and 3 GPU kernels on stream 7, plus one memcpy.

    GPU intervals (µs): K1 [100, 140], K2 [150, 170], memcpy [160, 180] (overlaps K2), K3 [300, 310].
    Union: [100, 140] + [150, 180] + [300, 310] = 40 + 30 + 10 = 80 µs busy over the span [100, 310] = 210 µs.
    Gaps between merged intervals: 10 µs and 120 µs.
    """
    ev = [{"ph": "M", "name": "process_name", "pid": 0, "args": {"name": "GPU 0"}},
          {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "python"}}]
    launches = [(90, 5, 100, 40, "k_gemm"), (140, 5, 150, 20, "k_norm"), (290, 5, 300, 10, "k_gemm")]
    for c, (lts, ldur, kts, kdur, name) in enumerate(launches, 1):
        ev.append({"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": 1, "tid": 1, "ts": lts,
                   "dur": ldur, "args": {"correlation": c, "cbid": 211}})
        ev.append({"ph": "X", "cat": "kernel", "name": name, "pid": 0, "tid": 7, "ts": kts, "dur": kdur,
                   "args": {"device": 0, "stream": 7, "correlation": c, "grid": [1, 1, 1], "block": [128, 1, 1]}})
    ev.append({"ph": "X", "cat": "cpu_op", "name": "aten::mm", "pid": 1, "tid": 1, "ts": 80, "dur": 20,
               "args": {"External id": 1}})
    ev.append({"ph": "X", "cat": "gpu_memcpy", "name": "Memcpy DtoD (Device -> Device)", "pid": 0, "tid": 7,
               "ts": 160, "dur": 20, "args": {"device": 0, "stream": 7, "correlation": 9}})
    return {"schemaVersion": 1, "deviceProperties": [{"id": 0, "name": "Tesla T4", "computeMajor": 7,
                                                      "computeMinor": 5}],
            "traceEvents": ev, "displayTimeUnit": "ms"}


def test_kernel_busy_hand_computed():
    r = ta.kernel_busy(synthetic_trace())
    assert r["gpu_span_us"] == 210 and r["gpu_busy_us"] == 80 and r["gpu_idle_us"] == 130
    assert r["busy_frac"] == pytest.approx(80 / 210)
    assert r["n_kernels"] == 3 and r["n_kernel_launch_calls"] == 3 and r["launch_cpu_us_total"] == 15
    assert r["time_by_category_us"] == {"kernel": 70.0, "gpu_memcpy": 20.0}
    assert r["n_gaps"] == 2 and r["gap_us_total"] == 130
    assert r["top_kernels"][0]["name"] == "k_gemm" and r["top_kernels"][0]["total_us"] == 50


def test_cpu_only_trace_has_no_gpu_events():
    t = synthetic_trace()
    t["traceEvents"] = [e for e in t["traceEvents"] if e.get("cat") not in ta.GPU_CATS]
    assert ta.kernel_busy(t)["has_gpu_events"] is False


def test_analyze_run_traces_writes_summaries_and_records_hta_errors(tmp_path):
    run = tmp_path / "run"
    (run / "traces").mkdir(parents=True)
    assert ta.analyze_run_traces(tmp_path / "nothing") is None
    with gzip.open(run / "traces" / "serving.pt.trace.json.gz", "wt") as f:
        json.dump(synthetic_trace(), f)
    res = ta.analyze_run_traces(run, use_hta=False)
    assert res["trace_files"] == ["serving.pt.trace.json.gz"]
    busy = json.loads((run / "hta" / "kernel_busy.json").read_text())
    assert busy["serving.pt.trace.json.gz"]["gpu_busy_us"] == 80
    assert json.loads((run / "hta" / "summary.json").read_text())["hta"] is None


def test_hta_on_synthetic_gpu_trace(tmp_path):
    pytest.importorskip("hta")
    d = tmp_path / "traces"
    d.mkdir()
    (d / "rank-0.json").write_text(json.dumps(synthetic_trace()))
    out = ta.run_hta(d, tmp_path / "hta")
    assert (tmp_path / "hta" / "temporal_breakdown.csv").exists()
    assert (tmp_path / "hta" / "idle_time_breakdown.csv").exists()
    t = out["temporal"][0]
    # HTA's idle/compute/non-compute must add up to the same span our own summary uses
    assert t["idle_time(us)"] + t["compute_time(us)"] + t["non_compute_time(us)"] == pytest.approx(210, abs=1)


def step_trace() -> dict:
    """Two profiler steps. Step 0 (GPU span [100, 200]): a gemm 40 µs, an attention kernel 10, a copy 5, a cat 5 and
    a norm 10 -> busy 70, idle 30; its first linear has input [4, 1, 3072] (decode, B = 4). Step 1 (GPU span
    [200, 400]): one prefill gemm of 150 µs; first linear input [2, 237, 3072] (prefill, B = 2, L = 237)."""
    ev = []
    for i, (cts, gts, gdur, shape) in enumerate([(50, 100, 100, [[4, 1, 3072], [3072, 3072]]),
                                                (190, 200, 200, [[2, 237, 3072], [3072, 3072]])]):
        ev.append({"ph": "X", "cat": "user_annotation", "name": f"ProfilerStep#{i}", "pid": 1, "tid": 1, "ts": cts,
                   "dur": 100})
        ev.append({"ph": "X", "cat": "gpu_user_annotation", "name": f"ProfilerStep#{i}", "pid": 0, "tid": 7,
                   "ts": gts, "dur": gdur})
        ev.append({"ph": "X", "cat": "cpu_op", "name": "aten::linear", "pid": 1, "tid": 1, "ts": cts + 5, "dur": 5,
                   "args": {"Input Dims": shape}})
    for ts, dur, name in [(100, 40, "cutlass_75_wmma_tensorop_f16_s161616gemm_f16"), (145, 10, "fmha_cutlassF_f16"),
                          (160, 5, "elementwise_kernel<direct_copy_kernel_cuda>"), (170, 5, "CatArrayBatchedCopy"),
                          (180, 10, "reduce_kernel<MeanOps>"), (210, 150, "turing_fp16_s1688gemm_fp16_128x128")]:
        ev.append({"ph": "X", "cat": "kernel", "name": name, "pid": 0, "tid": 7, "ts": ts, "dur": dur})
    return {"traceEvents": ev}


def test_step_breakdown_hand_computed():
    rows = ta.step_breakdown(step_trace())
    assert [r["step"] for r in rows] == ["ProfilerStep#0", "ProfilerStep#1"]
    d, p = rows
    assert (d["kind"], d["batch"], d["tokens_per_row"]) == ("decode", 4, 1)
    assert (d["gpu_span_us"], d["busy_us"], d["idle_us"], d["n_kernels"]) == (100, 70, 30, 5)
    assert (d["gemm_us"], d["attn_us"], d["copy_us"], d["cat_us"], d["other_us"]) == (40, 10, 5, 5, 10)
    assert (p["kind"], p["batch"], p["tokens_per_row"], p["gemm_us"], p["busy_us"]) == ("prefill", 2, 237, 150, 150)


def test_step_breakdown_written_by_analyze(tmp_path):
    (tmp_path / "traces").mkdir()
    with gzip.open(tmp_path / "traces" / "serving.pt.trace.json.gz", "wt") as f:
        json.dump(step_trace(), f)
    ta.analyze_run_traces(tmp_path, use_hta=False)
    lines = (tmp_path / "hta" / "step_breakdown.csv").read_text().splitlines()
    assert lines[0].startswith("step,kind,batch,tokens_per_row,gpu_span_us") and len(lines) == 3


def vllm_trace() -> dict:
    """vLLM-style kernels (no ProfilerStep markers). One ``rms_norm_kernel`` (not fused) opens each forward pass; its
    grid[0] = tokens in the forward. paged_attention grid[1] = decode rows; _fwd_kernel grid[0] = prefill sequences.
    F0 decode [1000, 1300): rms 5 + gemm 100 + paged 20 + fused norm 5 + gemm 50 = 180 busy, 3 tokens, 2 rows.
    F1 prefill-only [1300, 1600): rms 5 + awq gemm 200 + _fwd 30 = 235 busy, 43 tokens.
    F2 mixed [1600, 2000): rms 5 + gemm 150 + paged 20 + _fwd 30 + reduce 10 = 215 busy, 45 tokens, 2 rows, 1 prefill.
    A kernel before the first forward and the last (truncated) forward are dropped."""
    k = [(900, 7, "embedding_kernel", None),
         (1000, 5, "vllm::rms_norm_kernel<c10::Half>", [3, 1, 1]),
         (1010, 100, "turing_fp16_s1688gemm_fp16_128x64", None),
         (1120, 20, "vllm::paged_attention_v1_kernel<unsigned short>", [24, 2, 1]),
         (1150, 5, "vllm::fused_add_rms_norm_kernel<c10::Half, 8>", [3, 1, 1]),
         (1160, 50, "turing_fp16_s1688gemm_fp16_256x64", None),
         (1300, 5, "vllm::rms_norm_kernel<c10::Half>", [43, 1, 1]),
         (1310, 200, "vllm::awq::gemm_forward_4bit_cuda_m16nXk32<128>", None), (1520, 30, "_fwd_kernel", [1, 24, 1]),
         (1600, 5, "vllm::rms_norm_kernel<c10::Half>", [45, 1, 1]),
         (1610, 150, "turing_fp16_s1688gemm_fp16_128x64", None),
         (1770, 20, "vllm::paged_attention_v1_kernel<unsigned short>", [24, 2, 1]),
         (1800, 30, "_fwd_kernel", [1, 24, 1]),
         (1840, 10, "at::native::reduce_kernel<128, 4>", None),
         (2000, 5, "vllm::rms_norm_kernel<c10::Half>", [44, 1, 1])]
    ev = [{"ph": "X", "cat": "kernel", "name": n, "pid": 0, "tid": 7, "ts": ts, "dur": d,
           "args": {"grid": g or [1, 1, 1]}} for ts, d, n, g in k]
    return {"traceEvents": ev}


def test_vllm_forward_breakdown_hand_computed():
    rows = ta.vllm_forward_breakdown(vllm_trace())
    assert [r["kind"] for r in rows] == ["decode", "prefill", "mixed"]
    d, p, m = rows
    assert (d["n_tokens"], d["decode_rows"], d["prefill_seqs"]) == (3, 2, 0)
    assert (d["gpu_span_us"], d["busy_us"], d["idle_us"], d["n_kernels"]) == (300, 180, 120, 5)
    assert (d["gemm_us"], d["attn_us"], d["other_us"]) == (150, 20, 10)
    assert (p["n_tokens"], p["decode_rows"], p["prefill_seqs"], p["gemm_us"], p["busy_us"]) == (43, 0, 1, 200, 235)
    assert (m["n_tokens"], m["decode_rows"], m["prefill_seqs"]) == (45, 2, 1)
    assert (m["gpu_span_us"], m["busy_us"], m["attn_us"], m["other_us"]) == (400, 215, 50, 15)


def test_vllm_forward_breakdown_ignores_hf_traces():
    assert ta.vllm_forward_breakdown(step_trace()) == []


def test_forward_breakdown_written_by_analyze_for_vllm_traces_only(tmp_path):
    for name, tr in (("v", vllm_trace()), ("h", step_trace())):
        d = tmp_path / name / "traces"
        d.mkdir(parents=True)
        with gzip.open(d / "serving.pt.trace.json.gz", "wt") as f:
            json.dump(tr, f)
        ta.analyze_run_traces(tmp_path / name, use_hta=False)
    lines = (tmp_path / "v" / "hta" / "forward_breakdown.csv").read_text().splitlines()
    assert lines[0].startswith("forward,kind,n_tokens,decode_rows,prefill_seqs,t_start_us,gpu_span_us")
    assert len(lines) == 4
    assert not (tmp_path / "h" / "hta" / "forward_breakdown.csv").exists()


# --- P7-AC3: communication share per decode step in a TP=2 trace ---------------------------------------------------

def tp_trace(comm=(30, 40)) -> dict:
    """One rank of a TP=2 vLLM trace. F0 decode [1000, 1300): rms 5 + gemm 100 + nccl 30 + paged 20 + gemm 50 +
    nccl 40 = 245 busy; comm 70 (2 all-reduces). F1 decode [1300, 1500): rms 5 + gemm 100 + custom all-reduce 30 +
    paged 5 = 140 busy,
    comm 30. The custom all-reduce kernel counts as communication too."""
    k = [(1000, 5, "vllm::rms_norm_kernel<c10::Half>", [1, 1, 1]),
         (1010, 100, "turing_fp16_s1688gemm_fp16_128x64", None),
         (1110, comm[0], "ncclDevKernel_AllReduce_Sum_f16_RING_LL(ncclDevKernelArgsStorage<4096ul>)",
          None),
         (1150, 20, "vllm::paged_attention_v1_kernel<unsigned short>", [24, 1, 1]),
         (1180, 50, "turing_fp16_s1688gemm_fp16_256x64", None),
         (1240, comm[1], "ncclKernel_AllReduce_RING_LL_Sum_half(ncclWorkElem)", None),
         (1300, 5, "vllm::rms_norm_kernel<c10::Half>", [1, 1, 1]),
         (1310, 100, "turing_fp16_s1688gemm_fp16_128x64", None),
         (1420, 30, "void vllm::cross_device_reduce_1stage<half, 2>(...)", None),
         (1450, 5, "vllm::paged_attention_v1_kernel<unsigned short>", [24, 1, 1]),
         (1500, 5, "vllm::rms_norm_kernel<c10::Half>", [1, 1, 1])]
    return {"traceEvents": [{"ph": "X", "cat": "kernel", "name": n, "pid": 0, "tid": 7, "ts": ts, "dur": d,
                             "args": {"grid": g or [1, 1, 1]}} for ts, d, n, g in k]}


def test_forward_breakdown_counts_communication_kernels():
    rows = ta.vllm_forward_breakdown(tp_trace())
    assert [r["kind"] for r in rows] == ["decode", "decode"]
    a, b = rows
    assert (a["comm_us"], a["n_comm"], a["gemm_us"], a["busy_us"], a["gpu_span_us"]) == (70, 2, 150, 245, 300)
    assert (b["comm_us"], b["n_comm"], b["busy_us"]) == (30, 1, 140)
    assert a["other_us"] == 5  # the norm only: NCCL is not "other"


def test_comm_share_per_rank():
    rows = [dict(r, rank="rank0") for r in ta.vllm_forward_breakdown(tp_trace())]
    rows += [dict(r, rank="rank1") for r in ta.vllm_forward_breakdown(tp_trace(comm=(10, 10)))]
    s = ta.comm_share(rows)
    r0 = s["per_rank"]["rank0"]["decode"]
    assert r0["n"] == 2 and r0["comm_us_median"] == 50 and r0["span_us_median"] == 250
    assert r0["share_median"] == pytest.approx((70 / 300 + 30 / 200) / 2)
    assert r0["share_of_total"] == pytest.approx(100 / 500)
    assert r0["all_reduces_per_forward_median"] == 1.5
    assert s["per_rank"]["rank1"]["decode"]["comm_us_median"] == 25  # F0 10 + 10, F1 the custom all-reduce 30
    assert s["ranks"] == ["rank0", "rank1"]


def test_comm_share_is_empty_without_tp():
    assert ta.comm_share([dict(r, rank="r") for r in ta.vllm_forward_breakdown(vllm_trace())])["per_rank"]["r"][
        "decode"]["comm_us_median"] == 0


# --- P7 (p7d): vLLM 0.7.3 acknowledges /stop_profile before its workers have exported the trace -------------------


def _grow_later(path, chunks: int, every_s: float, delay_s: float = 0.0):
    """A background writer that creates ``path`` after ``delay_s`` and appends one chunk every ``every_s``."""
    import threading
    import time

    def w():
        time.sleep(delay_s)
        for _ in range(chunks):
            with open(path, "ab") as f:
                f.write(b"x" * 1000)
            time.sleep(every_s)

    t = threading.Thread(target=w, daemon=True)
    t.start()
    return t


def test_trace_export_wait_returns_once_every_rank_file_has_settled(tmp_path):
    """p7d: the runner stopped vLLM ~1 s after /stop_profile was acknowledged, and both TP ranks' traces were lost.
    The wait returns only when ``n_expected`` trace files exist and none has grown for ``settle_s``."""
    import time

    t1 = _grow_later(tmp_path / "rank0.pt.trace.json.gz", chunks=3, every_s=0.2, delay_s=0.3)
    t2 = _grow_later(tmp_path / "rank1.pt.trace.json.gz", chunks=5, every_s=0.2, delay_s=0.6)
    t0 = time.perf_counter()
    res = ta.wait_for_trace_export(tmp_path, n_expected=2, settle_s=0.5, timeout_s=20, poll_s=0.05)
    waited = time.perf_counter() - t0
    t1.join()
    t2.join()
    assert res["complete"] is True and res["error"] is None
    assert sorted(res["files"]) == ["rank0.pt.trace.json.gz", "rank1.pt.trace.json.gz"]
    assert res["sizes"] == {"rank0.pt.trace.json.gz": 3000, "rank1.pt.trace.json.gz": 5000}  # never a partial file
    assert waited >= 0.6 + 4 * 0.2 + 0.5 - 0.05 and res["wait_s"] == pytest.approx(waited, abs=0.2)


def test_trace_export_wait_times_out_with_the_files_it_saw(tmp_path):
    (tmp_path / "rank0.pt.trace.json.gz").write_bytes(b"x")  # one rank of two ever writes
    (tmp_path / "notes.txt").write_text("not a trace")
    res = ta.wait_for_trace_export(tmp_path, n_expected=2, settle_s=0.1, timeout_s=0.5, poll_s=0.05)
    assert res["complete"] is False and res["files"] == ["rank0.pt.trace.json.gz"]
    assert "1 of 2" in res["error"]


def test_trace_export_wait_handles_a_missing_directory(tmp_path):
    res = ta.wait_for_trace_export(tmp_path / "nope", n_expected=1, settle_s=0.1, timeout_s=0.3, poll_s=0.05)
    assert res["complete"] is False and res["files"] == [] and "0 of 1" in res["error"]
