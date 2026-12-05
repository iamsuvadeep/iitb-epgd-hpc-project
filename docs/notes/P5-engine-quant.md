# P5 implementation notes: vLLM (O2), prefix caching, INT4 (O3)

Decisions taken *within* the architecture during P5, and the **pre-run predictions**. Numbers here cite run IDs;
anything without a run ID is labelled a **prediction** or a source-code fact (vLLM v0.7.3 source read at the tag).
The predictions in §3 were committed **before** session 1 (`p5a`) ran; those in §9 before session 2 (`p5b`) (git history shows the order).

## 1. Replay variant (iv) (spec v1.5, SPEC 7.5)
- `replay.overall_scale`: per run, k_all = median S_real/S over **all** measured requests (idle starts *and* queued);
  median over runs. `replay.variant_iv_inputs` scales every S by k_all and keeps only the step-2a F shift (d_F) for idle
  starts (the idle-start k_S is replaced, not multiplied on top). Computed only when (ii) fails; `range_rel` includes it.
- Regenerated `results/p4-baseline-replay/replay.json` (code `a5f29b2`, 0 GPU-h). Relaxed tier: calibrated 0.13601
  req/s (1.360 users), uncalibrated 1.375, (b) factors 1.360, **(iv) 1.247 users** (k_all 1.0693, bracket
  0.12472–0.12608 req/s); range **8.3 %** ≤ 10 %, so no stop and no baseline relaxed sweep. Strict tier unchanged (its (ii)
  passed, so no (iv)). Relaxed baseline capacity for P5: **1.25–1.38 users** (a range, with both cards disclosed).

## 2. The vLLM backend (`backends/vllm_launcher.py`, `config.VllmBackendConfig`)
- **Own venv, exec'd server.** `llmserve serve` on a vllm backend builds the command and `os.execve`s
  `.venv-vllm/bin/python -m vllm.entrypoints.openai.api_server`: the runner's child pid *is* vLLM's pid, so telemetry
  and the process-group kill need no changes. The load generator, telemetry and analysis stay in `.venv`.
- **Fair settings enforced by config.** No `enforce_eager` unless `eager_ablation: <label>` is set with it (and vice
  versa); decoding is not a config option. Served decoding: vLLM 0.7.3's `ModelConfig.get_diff_sampling_param` ignores the
  checkpoint's `generation_config` unless `--generation-config` is set (we never set it), and `--override-generation-config`
  `{temperature 0, top_p 1, top_k -1, min_p 0, repetition_penalty 1.0}` makes the server log `Overwriting default chat
  sampling param with: {...}`: that log line is the AC1 check (parsed into `summary.backend.server_facts.served_decoding`).
  Requests carry `temperature: 0` and `max_tokens: 256` themselves.
- **Prompt parity.** vLLM renders `messages` itself, and the client must not change per backend (ARCH §1). The launcher
  writes a *pinned template* (the tokenizer's template with `{% set date_string = "26 Jul 2024" %}` in front) and passes
  `--chat-template`. `tests/test_vllm_launcher.py` checks it renders byte-identically to the HF path with the real
  Llama-3.2 template. The first generated output comparison against P3 (§3, `identical-output rate`) is the end-to-end check.
- **What every vLLM run records** (`summary.backend.server_facts`, `server_log`, `meta.server_versions`): GPU blocks and
  block size (from `vllm:cache_config_info`) = KV capacity in tokens, `gpu_memory_utilization`, `max_num_seqs`,
  `max_model_len`, chunked-prefill state (config, else "off unless the server logged it": V0 default for
  `max_model_len` ≤ 32k), prefix caching, CUDA-graph capture time/memory, vLLM's memory budget (weights / non-torch /
  activation peak / KV, from its own log: the F4 source), the served decoding line, quantisation-kernel lines, the GPU
  prefix-cache hit rate at the end of the run (`vllm:gpu_prefix_cache_hit_rate`; the server restarts for every run, so it
  covers warm-up and measured requests alike).
- **Profiler.** vLLM's `/start_profile` and `/stop_profile` (enabled by `VLLM_TORCH_PROFILER_DIR`, set from the run's
  `traces/` dir); the runner opens the window `start_s` after the first request. HTA works on the trace; the P4
  `ProfilerStep` markers do not exist in vLLM, so there is no per-step table, only HTA's temporal/idle/kernel breakdown.
- **Between runs.** vLLM claims 90 % of the card at start, so the runner waits until `nvidia-smi` shows < 1.5 GB used
  (idle T4: ~0.45 GB, P2 smoke runs) before starting the next server.
- Tested without vLLM: command line, pinned template, log and metrics parsers, a stub vLLM (same CLI, vLLM-shaped logs, our
  fake engine) driven end to end by `llmserve run`, including the profiler window.

## 3. Predictions (made before any P5 GPU run; roofs of the P4 session on card `GPU-0c2ab7e1`)
Inputs: weights 6.43 GB FP16 (3.21 B params), copy bandwidth 235.4 GB/s and sustained FP16 matmul 21.4 TFLOP/s
(`p4-roofs/20261110T064938-7af9183`; burst 41.8 at n = 2048 is not sustainable under the 70 W cap), KV 114 688 B per token
(28 layers × 2 × 8 KV heads × 128 × 2 B), prompt mean 234.9 tokens, shared prefix 203 tokens, output mean 69.0
(`results/workload/fleurs_en_hi_test.stats.json`, `p3-baseline-svc/20261109T184653-9bc91b5`), T4 14.56 GiB usable
(`results/kaggle-logs/vllm-probe-20261110T064948.txt`).

| Quantity | Arithmetic | Prediction |
|---|---|---|
| KV capacity, FP16, util 0.90 | 14.56 × 0.90 = 13.10 GiB − weights 5.99 − non-torch 0.05 − activation peak 1.4–2.0 GiB = 5.1–5.7 GiB ÷ 112 KiB/token | **3 000–3 300 blocks (48–53 k tokens)**; ~160 requests of 300 tokens fit, so KV does not bind below ~150 running sequences |
| Weights, AWQ INT4 g128 | 2.8 B quantised linears × 0.5 B + scales ≈ 1.46 GB + FP16 embeddings 0.79 GB | **≈ 2.1 GiB** (vs 5.99); KV budget 8.9–9.6 GiB → **84–89 k tokens, 1.7–1.8× the FP16 capacity** |
| B = 1 decode, FP16, CUDA graphs | 6.43 GB ÷ 235.4 GB/s = 27.3 ms; P4 eager `transformers` measured 35.5 ms (`p4-batchbench/20261110T065224-7af9183`) because of ~8 ms launch gaps, which graphs remove | **TPOT 29–33 ms** (1.06–1.2× the roofline) |
| B = 1 decode, INT4 | 2.25 GB ÷ 235.4 = 9.6 ms at the roofline; the plain AWQ kernel (sm75, no Marlin) reaches an unknown share of bandwidth | **TPOT 14–22 ms**: INT4 *does* speed up batch 1 here (H5 allows it not to; I predict it does) |
| Prefill per request, no cache | 235 tokens × 6.4 GFLOP = 1.5 TFLOP ÷ 21.4 TFLOP/s = 70 ms (+ attention, overhead) | **~80 ms of GPU time** (compute-bound, unlike decode) |
| Prefill, prefix cache hit | 192 of 235 tokens cached (12 full 16-token blocks of the 203-token prefix) → 43 tokens ≈ 13 ms | **~15–20 ms**; **hit rate 0.80–0.86** (cached blocks ÷ prompt blocks) |
| Saturation throughput, FP16 | per request: prefill 80 ms + decode share. Decode step ≈ 27.3 ms + 0.15 ms × B (KV reads), so 35 ms at B = 32, 41 ms at B = 64. Steady state at λ: prefill takes 0.08 λ of the GPU; decode runs in the rest | **9–10 req/s** (~600–700 tok/s) without prefix caching, KV-bound beyond; **18–24 req/s** with it |
| Capacity, strict, FP16 | no chunked prefill, so a prefill batch stalls every decode: TPOT ≈ step ÷ (1 − 0.08 λ) reaches the 100 ms bound near λ ≈ 6–7; TTFT P95 ≈ one prefill batch ≈ 0.5–0.9 s | **no cache: 55–70 users; prefix cache: 120–240 users** (both TPOT- or KV-bound, a wide prediction) |
| Capacity, relaxed | same bound for TPOT; TTFT bound 5 s rarely binds first | **≈ strict**, up to ~+15 % |
| P50 TTFT at λ = 4 req/s | no cache ≈ prefill 80 ms + waits; cache ≈ 15–20 ms + waits | **no cache 0.10–0.20 s, cache 0.04–0.08 s** |
| Quality | different kernels (xformers, graphs): rare argmax flips like O1's 94–95 % identical outputs; AWQ g128 on Hindi | **FP16 chrF++ within ±0.5 of 42.92** (reference `p3-baseline-svc/20261109T184653-9bc91b5`), mean n_out within 10 % of 69.0, cap-hit 0 %; **INT4 −1 to −4 chrF++** |

Hypotheses (predictions): **H3** confirmed with a large margin (O1 relaxed 6.0 users, `p4-o1-dyn16-sweep`); **H4** confirmed
(P50 TTFT down, capacity up 2–3×, because prefill is the dominant GPU cost per request); **H5** for LLM-S: KV capacity ×1.7–1.8 but
**capacity unchanged within noise** (KV does not bind at ≤ 100 running sequences), batch-1 TPOT 1.4–2× lower; the "INT4 matters most
when the model barely fits" half of H5 needs LLM-L (P7).
- **AWQ kernel (source fact, v0.7.3):** `awq` has `get_min_capability() = 75`; `awq_marlin` needs sm80, so the T4 gets
  the plain `awq` kernel and the server logs `awq quantization is not fully optimized yet`. For ≥ 256 tokens per forward the
  layer dequantises the whole weight to FP16 and runs a normal GEMM, so a large prefill batch pays a dequantisation pass
  (~1.4 GB read + 5.6 GB write ≈ 30 ms per forward, a prediction), while decode batches (< 256 tokens) use the fused `awq_gemm`.
  So INT4 may be **slower in prefill-bound regimes** even though it is faster at B = 1.

## 4. Settings and why (all recorded per run)
`max_model_len` 2048 (longest prompt 280 tokens + 256 new, `results/workload` stats); `max_num_seqs` 256 (KV binds first);
`gpu_memory_utilization` 0.90; chunked prefill at vLLM's default (off), V0 engine pinned (`VLLM_USE_V1=0`: the 0.7.3
default, stated so it cannot drift). These are identical across every P5 vLLM config, so each pair differs in one thing.
**Chunked prefill** would change the TPOT-vs-TTFT trade the predictions above rest on; it is a possible extra
ablation only if the budget allows (not planned).

## 5. Experiments (configs in `configs/experiments/p5/`, batches in `platforms/kaggle/batches/`)
- **Session 1 (`p5a`, one card):** FP16 prefix off vs on: bring-up (diagnostic), batch-1 service-time runs, saturation
  runs (16 req/s offered, 265 requests, to completion), strict and relaxed sweeps (n = 225, start rates from §3), one profiled
  run. Members of each pair run adjacent.
- **Session 2 (`p5b`, written after session 1):** the best FP16 configuration again plus the INT4 pair, same set, in
  one session (SPEC 7.2 v1.5).
- **Threats I already see:** (a) sweeps are bounded by the 265-sample manifest (n = 225), so at 10+ req/s a trace lasts
  ~20 s and the P95 comes from a finite-horizon transient (it may flatter vLLM; the saturation runs bound it from the
  other side); (b) at ≥ 10 req/s the client, vLLM's API server, the engine and the telemetry share Kaggle's few vCPUs: the
  send-lag check (P99 ≤ 10 ms, SPEC 7.1) decides whether a rate can be generated validly, and a harness-bound capacity
  will be reported as such; (c) each run restarts vLLM (~2 min), which dominates the sweeps' GPU time.

## 6. GPU-hour prediction
Session 1 ≈ 6 h (setup + vLLM venv + tests 0.4, roofs and bring-up 0.35, service-time runs 2 × 0.55, saturation 2 × 0.15,
four sweeps 4 × 0.8, profile 0.2); session 2 ≈ 6 h; **≈ 12 of the 14 h budget**. Quota: 18 h 42 m left this week at the
end of P4 (student, 2026-11-10).

## 7. Session 1 (`p5a`) in one page: what broke, what it taught, what changed
Card `GPU-1d5582f7` (a fifth T4; copy 233.2 → 237.5 GB/s, sustained matmul 22.1 → 20.8 TFLOP/s at start/end,
`p5-roofs/20261110T180749-6560bd0`, `p5-roofs/20261110T212426-6560bd0`); log `results/kaggle-logs/p5a-20261110T180113.log`;
all numbers below are reproduced by `docs/analysis/p5_evidence.py` (output committed). Wall time ≈ 3.4 h (log 18:01 → 21:30; to be
confirmed on the quota page).
- **Scorecard against §3 (predictions made before the run):**

| Quantity | Predicted | Measured | Verdict |
|---|---|---|---|
| KV blocks, FP16 | 3 000–3 300 | 3 428 (54 848 tokens), activation peak 1.18 GiB, not 1.4–2.0 (`p5-vllm-bringup/20261110T180803-6560bd0`) | slightly above |
| Prefix-cache hit rate | 0.80–0.86 | 0.839–0.841 (`p5-fp16pc-svc`, sweeps) | ✓ |
| B = 1 decode, FP16 | 29–33 ms | ITL fast mode 41.7–42.8 ms, TPOT P50 43–48 ms (`p5-fp16-svc`, `p5-fp16pc-svc`) | ✗ 1.5× off (roofline 27.6 ms from this session's 233.2 GB/s) |
| B = 1 TTFT P50 | 85–110 ms (no cache), 30–40 ms (cache) | 160 ms, 93 ms | ✗ |
| Strict capacity, no cache | 55–70 users | 35–40 (relaxed 35 [3.5, 4.0]; strict "40, upper bound open") | ✗ |
| Saturation throughput, no cache | 9–10 req/s | 5.6–5.7 req/s, 387–394 tok/s (`p5-fp16-sat`) | ✗ |
| Quality, FP16 | chrF++ within ±0.5 of 42.918, cap-hit 0 | 43.00 (no cache), 42.89 (cache); cap-hit 0; 94 % of outputs identical to P3 | ✓ |

  The model's *structure* held (decode-step-bound capacity, prefill stalls inflate TPOT) but its *parameters* were wrong. The T4 here runs
  heavily power-capped: while decoding at B = 1 the telemetry shows SM clock ~360–390 MHz at ~66 W (throttle reason 4 = software power
  cap), 750–810 MHz at higher batch sizes (`gpu.csv` of `p5-fp16-svc`, `p5-fp16-sweep-strict`). Prefill at 360–390 MHz runs at ~10 TFLOP/s
  (1.5 TFLOP in 160 ms), about half of the 21 TFLOP/s the prediction used: the clock explains TTFT; for the B = 1 step it is consistent
  with (not proven to be) the cause.
- **Streaming granularity (new, affects ITL not TPOT).** 8–19 % of the client-visible inter-chunk gaps are ~95–100 ms, in contiguous runs
  inside a request: two decode steps merged because vLLM holds back a text delta until it is valid UTF-8 (Hindi characters need several
  byte-fallback tokens). TPOT (E2E-based) is unaffected; the ITL histogram is bimodal (fast mode 42–43 ms).
- **Prefix-on sweeps crashed at 16 req/s: the client was the bottleneck** (`p5-fp16pc-sweep-strict`, `p5-fp16pc-sweep-relaxed`, `p5-fp16pc-sat`:
  send-lag P99 13–21 ms, valid = false; five invalid saturation repeats kept). The stall diagnostic shows 25–37 ms event-loop stalls whose
  CPU time equals their wall time: our own code parsing the burst of chunks one decode step releases. Prefix-on measured so far: passes at
  8 req/s (TPOT P95 84–86 ms, send-lag P99 4.3–6.4 ms), fails at 16 (P95 TPOT 187–197 ms, also invalid): **capacity ≥ 80 users, upper bound not
  validly measured**.
- **HTA of a profiled run** (`p5-fp16pc-profile`, 8 req/s offered so the queue never empties; evidence only): GPU idle 18.9–20.9 %, 93–94 % of
  it "host wait" (the CPU had not enqueued the next step); compute 79–81 % of the window, dominated by Turing FP16 GEMM kernels
  (`turing_fp16_s1688gemm_*`) and `paged_attention_v1_kernel` (~11 % of kernel time).

## 8. Changes after session 1 (all tested first, commit `6da4110`)
- **Load generator on aiohttp.** Per streamed chunk the client's CPU fell from ~230–300 µs (httpx: httpcore + h11 + anyio) to ~85–120 µs
  in a vLLM-like benchmark on the M1 (`docs/analysis/client_bench/`, ad-hoc diagnostic: no run ID), send-lag P99 at 16 req/s from 5–15 ms to 1–3 ms.
  Same timestamps, same open loop; a test fails if the pool is capped at 100 connections (mutation-checked). ARCH §6 allows "httpx (or aiohttp)"; the student
  approved the new dependency (pinned in `mac.txt` and `cuda.txt`). Runs of P2–P4 keep the httpx client they were measured with.
- **Sharded client** (`loadgen.workers`, default 1): N processes replay the trace on one shared absolute t0 (same open loop, same records, early stop
  decided over the whole trace). Benchmark: P99 send lag at 24 req/s 1.1 ms with 3 workers. P5 session-2 open-loop runs use `workers: 2`. Kaggle's
  CPU is ~2.5× slower than the M1 (inferred from the 25–37 ms stalls at ~50 streams), so even aiohttp alone would have been marginal near the prefix-on knee.
- Session-2 experiments carry new ids (`p5b-*`) so the sweeps never top up from session-1 runs on another card.

## 9. Predictions for session 2 (`p5b`), made before it ran (revised where session 1 corrected me)
- **Client:** send-lag P99 ≤ 10 ms at every rate up to 16 req/s with 2 workers (if not, that capacity is reported harness-limited, no CR: SPEC 7.1 stands).
- **FP16, prefix off:** capacity 3–4 req/s again (30–40 users); the knee is TPOT-bound at 4 req/s (P95 TPOT 99–106 ms across 6 runs there), so ±1 probe point is noise.
- **FP16 + prefix cache:** knee between 8 and 16 req/s, where P95 TPOT crosses 100 ms: **9–11 req/s (90–110 users)** strict and relaxed alike; ≥ 2.3× the prefix-off capacity.
- **INT4-AWQ:** weights ≈ 2.1 GiB; vLLM's memory budget then leaves ≈ 9.8 GiB for KV: **5 400–5 700 blocks (86–91 k tokens), ~1.6× the FP16 3 428**.
  The plain `awq` kernel (sm75), log line "awq quantization is not fully optimized yet". Batch-1 decode step (ITL fast mode): **18–30 ms**, i.e. 1.4–2.3× faster than FP16 (42 ms).
  *Revised after session 1:* capacity is bound by the decode step and the 100 ms TPOT, not by KV, so a cheaper weight read should raise it: **+10 % to +50 % over FP16 + cache**
  (session-0 prediction was "unchanged"). That would make H5's "INT4 matters only when the model barely fits" half wrong even for LLM-S; P7 tests it for LLM-L. chrF++ **−1 to −4** vs 42.918.
- **Chunked prefill (512-token budget):** with the prefix cache each prefill is only ~43 uncached tokens, so the stall chunking removes is small: **capacity within ±10 %** of FP16 + cache. Without the cache: **+10–30 %**.
- **HF baseline on this card:** batch-1 TPOT P50 **40–50 ms** (P3 card A, 1 110 MHz: 39.1 ms), i.e. about equal to vLLM's 43 ms: at B = 1 vLLM's win (CUDA graphs saving ~8 ms of launch gaps) may be hidden by the slow clock;
  its win is batching, not batch-1. This is the single-card comparison session 1 lacked.
- **GPU time:** ≈ 7.5 h (setup/tests 0.4, roofs + bring-up 0.2, service-time runs: FP16 + cache, INT4 and the HF baseline ~0.9 h each, saturation 5 × 0.15, eight sweeps ~0.45 h each,
  profiles 0.4, optional chunked-without-cache ~1 h). Session 1 took ≈ 3.4 h of the 14 h budget; this week's quota left 18 h 42 m at the end of P4.

## 10. Session 3 (`p5c`): profile of the best configuration (P5-AC4), predictions made before it ran
- **Why:** session 2's best configuration, FP16 + prefix cache + chunked prefill 512 (180 users, `p5b-fp16pc-chk-sweep-strict`), had no
  profiled run, and P5-AC4 asks for profiler + HTA of the best configuration. Approved by the student on 2026-11-11.
- **What runs (one card):** roofs at start and end (`p5c-roofs`); `p5c-fp16pc-profile` (anchor: FP16 + prefix cache, chunked OFF) and
  `p5c-fp16pc-chk-profile` (chunked ON), both at 8 req/s with the 2 s window 15 s after the first request, so the pair differs in one
  setting and repeats session 2's profile conditions; `p5c-fp16pc-chk-profile-r16` at 16 req/s (passed the SLO with margin in session 2),
  window from 8 s because 225 arrivals last ~14 s at that rate. 3 repeats each, all new experiment ids (a test now fails if a run or sweep
  experiment id appears in two batch files: `tests/test_kaggle_batches.py`).
- **Predictions (profiled runs; shares, not latencies, because the profiler inflates latency):**
  - kernel mix nearly unchanged at 8 req/s: FP16 GEMMs 70–80 % of kernel time and paged attention 7–10 % in both (chunking changes
    *when* prefill tokens are computed, not what is computed);
  - GPU idle 18–28 % of the window in both, ≥ 90 % of it host wait (as in `p5b-fp16pc-profile` and `p5-fp16pc-profile`);
  - fewer forward passes per output token with chunking (the anchor runs each ~43-token prefill as a separate forward; chunked folds it into a
    decode step); low confidence that the trace lets us count forwards exactly (vLLM V0 traces carry no ProfilerStep markers);
  - at 16 req/s (more streams per step): paged attention's share grows to 10–14 %, GEMMs stay ≥ 65 %, GPU busy share higher than at 8 req/s.
- **GPU time (prediction):** 0.7–0.9 h: setup + vLLM venv + tests ~0.4 h, 9 profiled runs × ~2.4 min (`p5b` profiles took 434–439 s per 3 runs)
  ≈ 0.37 h, roofs and analyze ~0.1 h. P5 so far 8.75 of 14 GPU-h.
- **Outcome (after the run):** scored in `docs/analysis/P5-engine-quant.md` §5.4 ("Session-3 predictions"): kernel mix and idle share
  as predicted (GEMM range slightly low); "fewer forwards per output token" wrong (more forwards, each serving fewer rows); at
  16 req/s attention 21.6–22.7 % (predicted 10–14 %) and the GPU *less* busy, because V0 runs mixed steps without CUDA graphs.
- **Analysis tool added for it:** `trace_analysis.vllm_forward_breakdown` (tests first) splits a vLLM trace into forward passes
  (decode / prefill-only / mixed, tokens, decode rows, GPU time by category) → `hta/forward_breakdown.csv`, also for the session-2
  profiles. The traces stay in the student's `p5b-traces.zip` / `p5c-traces.zip` (copied into the gitignored `traces/` dirs for
  the re-analysis); Kaggle's HTA CSVs are kept as written there.
