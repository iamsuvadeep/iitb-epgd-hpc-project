# P5 analysis: vLLM (O2), prefix caching and INT4 (O3). The step time under load sets the capacity

**Configuration:**
- vLLM 0.7.3 (V0 engine, CUDA graphs on, xFormers attention, pure greedy, `repetition_penalty` 1.0), its own venv
  (`requirements/vllm.txt`), started by `backends/vllm_launcher.py`; the client, telemetry and analysis are unchanged
  (ARCH §1). `max_model_len` 2048, `max_num_seqs` 256, `gpu_memory_utilization` 0.90 in every vLLM run.
- LLM-S = `meta-llama/Llama-3.2-3B-Instruct` FP16 @ `0cb88a4`; INT4 = the prebuilt AWQ checkpoint
  `casperhansen/llama-3.2-3b-instruct-awq` @ `272b3bd` (4-bit, group 128, GEMM format, zero point; quantised by its
  author, so the method and calibration data are not ours; `configs/models/llm_s_int4.yaml`).
- Kaggle, 1× Tesla T4 used (both sessions had two T4s; device 0 only). **Session 1** (`p5a`, code `6560bd0`) on card
  `GPU-1d5582f7`; **session 2** (`p5b`, code `ea2dccd`) on card `GPU-6326f303`; **session 3** (`p5c`, code `3ccaac2`,
  profiles only) on card `GPU-00e9fc92`. Every pair compared below (prefix off/on, FP16/INT4, chunked prefill off/on,
  vLLM/HF at batch 1) ran in one session on one card (SPEC 7.2 v1.5): session 2 for the measurements, session 3 for the
  chunked-prefill profile and its anchor.

**Where the numbers come from:** run IDs and experiment ids are given inline; every derived number is recomputed from
committed run directories by [`p5_evidence.py`](p5_evidence.py), output committed as
[`P5-engine-quant-evidence.txt`](P5-engine-quant-evidence.txt). **(prediction)** marks predictions. Implementation notes
and the predictions as committed before each session: [`docs/notes/P5-engine-quant.md`](../notes/P5-engine-quant.md)
(§3 before session 1, §9 before session 2, §10 before session 3).

---

## 0. Results in six lines
1. **vLLM serves 50 users per T4 at the strict SLO** (FP16, no prefix cache; `p5b-fp16-sweep-strict`, bracket 5–6
   req/s), where our own batching was censored below 0.5 users and gave 6.0 users at the relaxed tier. **H3 confirmed.**
2. **Prefix caching doubles it: 100 users** (`p5b-fp16pc-sweep-strict`, bracket 10–12 req/s), hit rate 0.84, and halves
   P50 TTFT at 4 req/s (141 → 69 ms). **H4 confirmed.**
3. **INT4 lowers it to 70 users** (`p5b-int4pc-sweep-strict`, bracket 7–8 req/s), although INT4 is 1.7× faster at batch 1
   (17.3 vs 29.0 ms per token) and holds 1.66× more KV cache. At capacity the KV cache is only 4–11 % full, so memory is
   not what limits capacity; the AWQ kernel's cost grows faster with batch size than the FP16 GEMM's. **H5: the
   memory part is confirmed, the capacity part refuted for LLM-S, the batch-1 caveat refuted.**
4. **An ablation I predicted to do nothing gave the largest gain:** chunked prefill on top of the prefix cache serves
   **180 users** (`p5b-fp16pc-chk-sweep-strict`, bracket 18–20 req/s), +80 % (predicted ±10 %). It sits on the SLO edge for
   this trace length (§9.1), so ≥ 160 users is the robust statement. The profile shows why (§5.4): without chunking,
   ~40-token prefills run as separate forward passes of ~37 ms that stall every decode, 28–36 % of the GPU's busy time;
   with chunking there are none, and carrying a prefill costs a decode step ~3–4 ms.
5. **Strict = relaxed for every vLLM configuration:** every capacity is set by P95 TPOT crossing 100 ms; at the first
   failing point of every sweep P95 TTFT was ≤ 0.44 s (and < 1 s at every point tested, up to 32 req/s). The
   bottleneck is the **decode step time under load**, which grows by 1.0–2.3 ms for every extra concurrent stream (§5.1).
6. Same-card batch 1: vLLM 29.0 ms per token vs `transformers` 40.1 ms (`p5b-fp16pc-svc` vs `p5b-hf-svc`); vLLM's step
   is 1.03× the weight-read roofline (H1 holds tightly on this card).

![F5](../../report/figures/F5_waterfall.png)

---

## 1. What ran

| Experiment (session 2 = `p5b`, card `GPU-6326f303`) | What it is | Runs |
|---|---|---|
| `p5b-roofs` | copy/read bandwidth and FP16 matmul roofs, start and end of session | `20261111T050411-ea2dccd`, `20261111T100322-ea2dccd` |
| `p5b-int4pc-bringup` | INT4 + prefix cache at 1 req/s, 100 measured (diagnostic: kernel lines, memory) | 3 runs, `20261111T050427…051046` |
| `p5b-fp16pc-svc`, `p5b-int4pc-svc`, `p5b-hf-svc` | batch-1 service time, back to back, 265 measured (also quality) | 3 runs each (§4.1) |
| `p5b-{fp16,fp16pc,int4pc,fp16pc-chk,fp16-chk}-sat` | 265 requests offered at 16 req/s, run to completion (not a latency point) | 3 runs each |
| `p5b-{fp16,fp16pc,int4pc,fp16pc-chk,fp16-chk}-sweep-{strict,relaxed}` | SPEC 7.3 capacity sweeps, n = 225 (202 measured) per run, `loadgen.workers: 2` | 8–11 runs each (§4.2) |
| `p5b-fp16pc-profile`, `p5b-int4pc-profile` | 8 req/s with a 2 s vLLM torch-profiler window (evidence only) | 3 runs each (§5) |

| Experiment (session 3 = `p5c`, card `GPU-00e9fc92`, profiles only) | What it is | Runs |
|---|---|---|
| `p5c-roofs` | roofs, start and end: copy 239.2 / 234.0 GB/s, read 269.4 / 269.2, matmul n = 2048 42.1 / 43.0 TFLOP/s | `20261111T123539-3ccaac2`, `20261111T125856-3ccaac2` |
| `p5c-fp16pc-profile` | anchor: FP16 + prefix cache, chunked off, 8 req/s, 2 s window from 15 s | `20261111T123554`, `…123843`, `…124110` |
| `p5c-fp16pc-chk-profile` | the best configuration (chunked prefill 512), same load and window | `20261111T124339`, `…124600`, `…124818` |
| `p5c-fp16pc-chk-profile-r16` | the best configuration at 16 req/s, window from 8 s | `20261111T125044`, `…125327`, `…125610` |

Session 1 (`p5a`, card `GPU-1d5582f7`): FP16 prefix off and on (`p5-fp16-*`, `p5-fp16pc-*`); its results and its
failures (both prefix-on sweeps crashed on client send lag) are in the notes §7 and the first half of the evidence file.
Here it is used only as a cross-session repeat (§7), never as one half of a pair.

All 125 session-2 runs: success rate 1.000, no early stop, cap-hit 0, every send-lag check valid (worst P99 4.17 ms,
`p5b-fp16pc-sat/20261111T061540-ea2dccd`), commit `ea2dccd` clean (evidence file, "SESSION 2"). The batch log
(`results/kaggle-logs/p5b-20261111T044829.log`) has 46 lines, all rc = 0; 04:48:29 → 10:06 UTC; **5 h 19 min of GPU time**
by the quota page (student), session 1 3 h 26 min. Session 3 (`results/kaggle-logs/p5c-20261111T122651.log`): 9 batch lines,
all rc = 0, 12:26:51 → ~13:03:30 UTC (≈ 0.6 h by log; quota page: student). All 9 profiled runs send-lag valid (P99 ≤ 3.0 ms),
success 1.000, commit `3ccaac2` clean.

## 2. The card, and why the same model ran 1.5× faster in session 2

| | session 1, `GPU-1d5582f7` | session 2, `GPU-6326f303` |
|---|---|---|
| copy bandwidth (GB/s), start/end | 233.2 / 237.5 (`p5-roofs`) | **234.1 / 235.2** (`p5b-roofs`) |
| read bandwidth (GB/s) | — | 269.6 / 268.9 |
| FP16 matmul, n = 2048 / sustained n ≥ 4096 (TFLOP/s) | — / 22.1–20.8 | 41.3–42.1 / 22.3–24.4 |
| busy SM clock (telemetry, util > 90 %) | 360–390 MHz at B = 1, 750–810 under load | **945 MHz at B = 1** (`p5b-fp16pc-svc`), 975–1050 under load |
| power, throttle reason | ~66 W, software power cap | ~68 W, software power cap in every busy sample |
| vLLM FP16 batch-1 ITL (fast mode) | 41.7–42.8 ms | **28.5 ms** |

The **bandwidth roofs agree within 2 %**, yet the batch-1 decode step differs 1.5×. The copy roof is a short burst that
runs before the power cap pulls the clock down, while decode runs for minutes under the cap. At 360–390 MHz even a
memory-bound kernel can't issue loads fast enough to reach the bandwidth (an explanation consistent with the data, not
proven). The lesson for the report: **a same-session roof is necessary but not sufficient; the telemetry clock is
the second half of the card's identity.** That is why every P5 pair ran on one card (SPEC 7.2 v1.5).

## 3. Predictions (made before the measurements they predict)

### 3.1 Roofline for one decode step, on this card's roof
A decode step at batch 1 must read every weight once. The time is at least **bytes ÷ bandwidth**:
- FP16: vLLM loads 6.02 GiB of weights = 6.46 GB; ÷ 234.1 GB/s = **27.6 ms** (24.0 ms on the read roof).
- INT4: 2.14 GiB = 2.30 GB; ÷ 234.1 GB/s = **9.8 ms** (8.5 ms on the read roof).
- So INT4's floor is 2.8× lower. At batch B, each weight read is shared by B tokens, so the step should stay near
  this floor until the arithmetic catches up. FP16 GEMM arithmetic intensity at batch B ≈ B FLOP per byte; the T4's ridge
  is ~22 TFLOP/s ÷ 234 GB/s ≈ 94 FLOP/byte (sustained roof), so an FP16 decode step stays memory-bound up to B ≈ 90.

### 3.2 Queueing: what sets the capacity
In continuous batching a new request joins the running batch at the next step, so nobody waits for a whole batch
(the P4 head-of-line effect is gone). What a user feels instead is the **step time**: every token of every running
request waits one step. More users → more concurrent streams N → longer steps → higher TPOT. Capacity is where P95 TPOT
reaches 100 ms. (TTFT stays low because a newcomer's prefill is scheduled at once.)

### 3.3 Scorecard of the session-2 predictions (notes §9, committed before `p5b` ran)

| Quantity | Predicted | Measured (session 2) | Verdict |
|---|---|---|---|
| client send lag with 2 workers | P99 ≤ 10 ms up to 16 req/s | ≤ 4.17 ms in all 125 runs, up to 32 req/s | ✓ |
| FP16, prefix off | 30–40 users | **50** (bracket 50–60) | ✗ (faster card, §2) |
| FP16 + prefix cache | 90–110 users, ≥ 2.3× prefix off | **100**, 2.0× | ✓ / ✗ |
| INT4 weights | ≈ 2.1 GiB | 2.14 GiB | ✓ |
| INT4 KV blocks | 5 400–5 700 | 5 698 (91 168 tokens) | ✓ |
| INT4 kernel | plain `awq`, "not fully optimized" line | exactly that (§4.4) | ✓ |
| INT4 batch-1 ITL (fast mode) | 18–30 ms | 17.0 ms | ✗ (slightly faster) |
| **INT4 capacity** | **+10 % to +50 % over FP16 + cache** | **−30 % (70 vs 100 users)** | **✗ wrong sign** |
| INT4 chrF++ | −1 to −4 vs 42.918 | −1.49 (41.43) | ✓ |
| **chunked prefill, with cache** | **within ±10 %** | **+80 % (180 vs 100)** | **✗** |
| chunked prefill, no cache | +10 to +30 % | +20 % (60 vs 50) | ✓ |
| HF batch-1 TPOT P50 | 40–50 ms | 40.1 ms | ✓ |
| vLLM vs HF at batch 1 | about equal | vLLM 1.38× faster | ✗ |
| GPU time | ≈ 7.5 h | 5 h 19 min | ✗ (less) |

The two big misses (INT4, chunked prefill) share a cause: I reasoned about **bytes and tokens**, but under load the
cost that matters is **how the step time grows with the number of streams**, and how many separate steps the GPU must
run. §5 measures exactly that. Session-0 predictions (notes §3) for INT4: batch-1 TPOT 14–22 ms ✓ (17.3); KV ×1.7–1.8 ✗
narrowly (×1.66); "capacity unchanged within noise" ✗ (−30 %).

## 4. Measurements

### 4.1 Batch 1, same card (back to back; median of 3 runs, each 265 measured)

| | vLLM FP16 + cache `p5b-fp16pc-svc` | vLLM INT4 + cache `p5b-int4pc-svc` | HF `transformers` `p5b-hf-svc` |
|---|---|---|---|
| runs | `20261111T051354`, `…052500`, `…053553` | `20261111T054647`, `…055340`, `…060033` | `20261111T084449`, `…085849`, `…091236` |
| TTFT P50 | 69.8 ms | 61.8 ms | 103.9 ms |
| TPOT P50 | **29.0 ms** | **17.3 ms** | **40.1 ms** |
| ITL fast mode (one step) | 28.5 ms | 17.0 ms | 39.1 ms |
| ITL ÷ roofline on the copy roof (§3.1) | **1.03×** (27.6 ms) | 1.73× (9.8 ms) | 1.42× (27.6 ms) |
| busy SM clock | 945 MHz | 1 020 MHz | 1 200 MHz |
| chrF++ / BLEU (measured 265) | 42.89 / 18.20 | 41.43 / 17.07 | 42.92 / 18.20 |
| outputs identical to P3 reference | 94.0 % | 4.5 % | 100 % |
| mean n_out, cap-hit | 68.9, 0 | 67.5, 0 | 69.0, 0 |

- **vLLM's batch-1 step is at the roofline** (1.03×). The HF path is 1.42× above it at a *higher* clock: its extra
  ~11 ms per token is the eager-PyTorch kernel-launch overhead that CUDA graphs remove (P4 measured 5–8 ms per step of
  GPU idle waiting for launches). This is the cleanest H1 measurement of the project (same card, same session).
- **INT4 is 1.7× faster at batch 1** but only reaches 1.73× its own roofline: dequantising costs ALU time that FP16
  doesn't pay (§5.3).
- The HF run reproduces the P3 reference text exactly (100 %, chrF++ 42.918): the prompt path and greedy decoding are
  identical across stacks, so vLLM's 94 % is FP16 rounding in different kernels, not a prompt difference.

### 4.2 Capacity sweeps (session 2; median over a point's repeats; 3 repeats at both bracket points)

| Configuration | strict capacity | relaxed | P95 TPOT at the bracket (pass → fail) | P95 TTFT at fail | P50 TTFT at 4 req/s | out tok/s at capacity (strict sweep) |
|---|---|---|---|---|---|---|
| FP16, prefix off `p5b-fp16-sweep-*` | **50 users** [5, 6] req/s | 50 | 87.5–87.9 → 110.9–117.2 ms | 0.34 s | 141 ms | 316 |
| FP16 + prefix cache `p5b-fp16pc-sweep-*` | **100** [10, 12] | 100 | 86.0–88.3 → 108.9–111.7 | 0.13 s | 69 ms | 561 |
| INT4 + prefix cache `p5b-int4pc-sweep-*` | **70** [7, 8] | 70 | 86.5–92.3 → 141.8–152.3 | 0.22 s | 72 ms | 406 |
| FP16 + cache + chunked 512 `p5b-fp16pc-chk-sweep-*` | **180** [18, 20] | 180 | 96.9–99.3 → 112.1–116.4 | 0.37 s | 75 ms | 791 |
| FP16 + chunked 512 `p5b-fp16-chk-sweep-*` | **60** [6, 7] | 60 | 87.2–91.2 → 104.2–109.0 | 0.44 s | 137 ms | 371 |

(TPOT, TTFT and tokens/s from the strict sweeps. The relaxed sweeps repeat every point independently and agree; §8 and F5
quote the relaxed sweeps' tokens/s, which differ only for INT4 (407) and chunked (793): evidence file.)
- **Every capacity is TPOT-bound.** At each sweep's first failing point P95 TTFT was 0.13–0.44 s (the highest anywhere:
  0.98 s at 32 req/s, `p5b-fp16pc-chk-sweep-strict`), so the strict and relaxed sweeps find the same capacity; the relaxed
  tier adds nothing for continuous batching.
- Both tiers are real sweeps with closed brackets, monotone paths, and 3 repeats at both bracket points (SPEC 7.1, 7.3).
- F2 (P5 only): ![F2 P5](../../report/figures/F2_latency_kaggle_meta-llama-llama-3-2-3b-instruct_p5.png)
- F3 (all configurations, every row named by its card): ![F3](../../report/figures/F3_capacity_kaggle_meta-llama-llama-3-2-3b-instruct.png)

### 4.3 Saturation runs (16 req/s offered, 265 requests to completion)
`p5b-fp16-sat` P95 TPOT 401–415 ms, P95 TTFT 10.4–11.0 s (overloaded); `p5b-fp16pc-sat` 169–173 ms / 0.18–0.19 s;
`p5b-int4pc-sat` 403–413 ms / 0.44–0.46 s; `p5b-fp16-chk-sat` 185–190 ms / 10.5–11.1 s; and **`p5b-fp16pc-chk-sat` passes
the SLO at 16 req/s** (P95 TPOT 84–88 ms, P95 TTFT 0.22–0.23 s), consistent with its sweep. Their "achieved req/s"
(7.0–11.2) is not a throughput ceiling: 265 arrivals at 16 req/s last 16.5 s and the window includes the drain.

### 4.4 Memory (F4) and the INT4 server facts
vLLM's own budget at `gpu_memory_utilization` 0.90 is 13.11 of 14.56 GiB in both cases (`p5b-fp16pc-svc`,
`p5b-int4pc-svc`, first runs' server logs):

| | weights | KV cache | other (activation peak 1.18, non-torch 0.05) | KV blocks (tokens) | NVML peak − idle 448 MB |
|---|---|---|---|---|---|
| FP16 | 6.02 GiB | 5.86 GiB | 1.23 GiB | 3 428 (54 848) | 12.37 GiB |
| INT4-AWQ | 2.14 GiB | **9.74 GiB** | 1.23 GiB | **5 698 (91 168)**, ×1.66 | 12.61 GiB |

![F4](../../report/figures/F4_memory_p5.png)

- The 3.88 GiB INT4 saves goes **entirely to the KV cache** (vLLM sizes the KV pool as "budget minus everything else").
- INT4 server log: `awq quantization is not fully optimized yet. The speed can be slower than non-quantized models.`;
  attention `Using XFormers backend`; CUDA graphs captured in 24 s (0.31 GiB, vs 20 s / 0.17 GiB FP16). The decode kernel
  in the profile is `vllm::awq::gemm_forward_4bit_cuda_m16nXk32` (the plain AWQ GEMM; Marlin needs sm80).
- Served decoding (every vLLM run): `repetition_penalty 1.0, temperature 0.0, top_k −1, top_p 1.0, min_p 0.0` (P5-AC1).
- Under load the NVML peak reaches up to 14.55 GiB − idle in `p5b-fp16pc-sweep-strict` (16 req/s point), above vLLM's
  13.11 GiB budget: memory vLLM's start-up profile did not see (larger prefill batches through PyTorch's caching allocator,
  plus the CUDA context); not investigated further.

### 4.5 How full is the KV cache at capacity? (vLLM's own 5 s log lines, max per run)
| at the bracket's passing point | max running requests | max KV usage |
|---|---|---|
| FP16, prefix off, 5 req/s | 32 | 16.0 % |
| FP16 + cache, 10 req/s | 62–63 | 10.9–11.0 % |
| **INT4 + cache, 7 req/s** | 43–46 | **4.3–4.7 %** |
| FP16 + cache + chunked, 18 req/s | 104–108 | 18.0–18.7 % |

**The KV cache never binds.** Translation requests are short (~235 prompt + ~69 output tokens), and the TPOT bound is reached
at 30–110 concurrent streams, far below the 180 (FP16) or 300 (INT4) streams the cache could hold. So **memory capacity is
not the bottleneck for LLM-S on a T4**, and a technique that only frees memory cannot raise capacity here.

## 5. Explanation: the bottlenecks, with evidence

### 5.1 Bottleneck 1 (sets every capacity): the decode step grows with the number of streams
For every sweep run, the client's timestamps give the average number of requests that are decoding at once,
N = Σ(t_last − t_first) ÷ window, and the run's median TPOT. A straight line fits each configuration well:

| Configuration | TPOT P50 ≈ | runs, N range | the line reaches 100 ms at N ≈ |
|---|---|---|---|
| FP16, prefix off | 27.0 ms + **2.09 ms × N** | 17, 5–62 | 35 |
| FP16 + cache | 27.8 ms + **1.26 ms × N** | 18, 11–80 | 57 |
| INT4 + cache | **9.9 ms** + **2.26 ms × N** | 16, 7–46 | 40 |
| FP16 + cache + chunked | 23.4 ms + **1.01 ms × N** | 22, 9–102 | 75 |
| FP16 + chunked | 25.1 ms + 1.85 ms × N | 17, 5–46 | 41 |

(Evidence file, "TPOT vs concurrent decoding streams". P50, not P95, so the "100 ms" column only ranks the configurations.)

How to read it:
- **The intercept is an extrapolation, not a measured step.** These are local fits over N ≈ 5–102, so compare the
  slopes only. For FP16 (27.0 ms) and FP16 + cache (27.8 ms) the intercept happens to sit at the weight-read roofline
  27.6 ms (§3.1). It does not for the others: FP16 + cache + chunked gives 23.4 ms, *below* the roofline, which no
  real step can be; INT4's 9.9 ms is near its 9.8 ms roofline but far below its measured batch-1 step of 17.3 ms
  (§4.1). (Corrected in P8 after the guide's review; the earlier text read the intercept as the batch-1 floor.)
- **The slope is the price of one more user, paid by everyone.** It holds the per-stream decode work (attention over that
  stream's KV, its share of the GEMM) **and** the decode time lost to other users' prefills (§5.2). The slope, not the
  intercept, decides where the 100 ms line is crossed, and so the capacity.
- **Little's law links N to λ:** N ≈ λ × (time a request spends decoding) ≈ λ × n_out × TPOT. A larger slope raises TPOT,
  which raises N at the same λ, which raises TPOT again: TPOT climbs faster than linearly in λ near the bound (e.g. FP16
  + cache: 4 → 8 → 10 → 12 req/s gives N 11 → 30 → 42 → 55).

### 5.2 Why prefix caching doubles capacity (H4)
- **Per request, the GPU must prefill the prompt** (~235 tokens; 1.5 TFLOP, compute-bound) before it can decode. With the
  prefix cache, 192 of those tokens (the system prompt and the few-shot pairs, 12 full 16-token blocks of the 203-token
  shared prefix) are already in the KV cache. The hit rate is **0.839–0.841** in every prefix-on run, as predicted
  (0.80–0.86). Only ~43 tokens are computed.
- **Without chunked prefill, vLLM V0 runs a prefill as its own forward step, and every running decode waits for it.**
  A shorter prefill means a shorter pause for everyone. That is the slope falling from 2.09 to 1.26 ms per stream. TTFT
  falls with it: P50 TTFT at 4 req/s is **141 → 69 ms** (`p5b-fp16-sweep-strict` vs `p5b-fp16pc-sweep-strict`, one run
  each; relaxed sweeps 135 → 70 ms).
- Capacity: **50 → 100 users** (2.0×). The prediction of ≥ 2.3× assumed prefill is most of the GPU time per request; it is
  less, because the decode part is ~69 steps of a memory-bound step.

### 5.3 Why INT4 lowers capacity (H5)
- **At batch 1 INT4 wins**: 1/2.8 of the bytes, measured batch-1 TPOT 17.3 vs 29.0 ms (§4.1).
- **But its slope is 1.8× FP16's** (2.26 vs 1.26 ms per stream), so the lines cross at N = (27.8 − 9.9) ÷ (2.26 − 1.26)
  ≈ **18 streams**, inside both fitted ranges (11–80 and 7–46). Above that INT4 is slower per token, and at the SLO (N ≈ 40–60) it is clearly slower: at 8 req/s
  INT4's P95 TPOT is 142–152 ms vs FP16 + cache's 70 ms at the same rate (`p5b-int4pc-sweep-strict` vs
  `p5b-fp16pc-sweep-strict`).
- **Profiler evidence** (HTA kernel breakdown, 8 req/s, 2 s windows, 3 runs each; the profiler inflates latency, so these
  are shares, not times):

  | share of GPU kernel time | FP16 + cache `p5b-fp16pc-profile` | INT4 + cache `p5b-int4pc-profile` |
  |---|---|---|
  | weight GEMMs | `turing_fp16_s1688gemm_*` 73.4–77.2 % (two tile shapes) | **`awq::gemm_forward_4bit_cuda_m16nXk32` 71.6–71.7 %** |
  | split-K reduction after the AWQ GEMM | — | `at::native::reduce_kernel` 7.4–7.5 % |
  | FP16 GEMM in the INT4 run | — | 4.2–4.3 % (vLLM dequantises whole weights for forwards ≥ 256 tokens, i.e. prefill-heavy steps) |
  | paged attention | 7.1–8.4 % | 7.6–8.0 % |
  | GPU busy in the window | 74.2–75.6 % | 77.9–79.5 % |

- **Mechanism (arithmetic = an estimate, not a measurement).** The kernel's name says it: it computes the output in tiles
  of **16 rows (m16)** of the batch. Each tile unpacks every 4-bit weight it uses to FP16 (shift, mask, convert, subtract
  the zero point, multiply by the scale) before the tensor cores can use it. A batch of N streams needs ⌈N/16⌉ tiles, so
  the **unpacking work grows with the batch**, unlike the FP16 GEMM whose weight read is shared by the whole batch.
  Estimate: ~2.8 × 10⁹ quantised weights × 4–8 simple ops = 1.1–2.2 × 10¹⁰ ops per tile; at ~950 MHz × 2 560 CUDA cores
  ≈ 2.4 × 10¹² ops/s that is 5–9 ms per 16 streams, **0.3–0.6 ms per stream**. The measured extra slope is 2.26 − 1.26 =
  **1.0 ms per stream**: dequantisation explains about half; the split-K reduction (7.4 % of kernel time) and a less
  efficient Turing tensor-core path are the rest (not separated).
- **The GPU sees the same thing.** Splitting the profiled traces into forward passes (one `rms_norm_kernel` opens each;
  `hta/forward_breakdown.csv`, written by `llmserve analyze`; evidence "per-forward GPU breakdown"): INT4 decode steps take
  **61.3–64.8 ms** of GPU time at 56–64 decode rows, FP16 + cache decode steps **40.5–43.1 ms** at 40–48 rows (`p5b-*-profile`,
  same card, 8 req/s; rows are padded to the CUDA-graph size): INT4 at 56–64 rows costs 1.4–1.6× FP16 at 40–48 rows. The row
  ranges don't overlap, so this is not an equal-batch ratio, but it shows the crossover the client fit predicts (~18 streams):
  at batch 1 INT4's step is 0.6× FP16's (§4.1), at 50–60 streams it is clearly above. The profiled INT4 server also builds up a larger batch at the same offered load, because each step is slower.
- **The KV memory INT4 frees is unused** (§4.5: 4.3–4.7 % full at INT4's capacity). This is the roofline lesson of the
  phase: **INT4 moves the batch-1 step down the memory roof, but under load the step becomes compute-bound on
  dequantisation, and memory was never the binding resource.**

### 5.4 Why chunked prefill gives +80 % with the prefix cache (and +20 % without)
- With `enable_chunked_prefill` (budget `max_num_batched_tokens` 512; log line `Chunked prefill is enabled with
  max_num_batched_tokens=512`), vLLM V0 builds **mixed steps**: all running decodes first, then prefill tokens up to the
  512-token budget, **in the same forward pass**. A prefill no longer pauses the decodes; it rides along.
- With the prefix cache a prefill is ~43 tokens, so a decode step of ~60–100 streams plus one or two prefills stays
  memory-bound and costs almost nothing extra. That removes most of the prefill share of the slope: 1.26 → **1.01 ms per
  stream**, and the 100 ms crossing moves from N ≈ 57 to ≈ 75 (§5.1), i.e. **100 → 180 users**.
- Without the cache a prefill is ~235 tokens, a large part of the 512 budget, and it makes the mixed step compute-heavy:
  the slope only falls from 2.09 to 1.85, **+20 %**.
- The price is TTFT, as expected: P50 TTFT at capacity 183 ms (18 req/s) vs 85 ms for FP16 + cache at its capacity
  (10 req/s); P95 TTFT stays ≤ 0.28 s, far inside the 1 s SLO.
- **Measured in the traces (session 3, one card, 8 req/s, 2 s windows; `p5c-*-profile`, evidence "per-forward GPU breakdown"):**

  | per 2 s window, 3 runs each | chunked OFF `p5c-fp16pc-profile` | chunked ON `p5c-fp16pc-chk-profile` |
  |---|---|---|
  | forward passes | 31–34 | 36–37 |
  | decode-only forwards (GPU busy, median) | 20–21 (43.3–47.1 ms, 48–64 rows) | 25–28 (39.5–39.8 ms, 24 rows) |
  | **prefill-only forwards** (median tokens; GPU busy) | **11–13** (44–49 tokens; **37.1–37.3 ms each**) | **0** |
  | mixed forwards (decodes + a prefill in one pass) | 0 | 9–11 (64 tokens, 22–23 rows; 42.6–44.1 ms) |
  | share of GPU busy time with every decode stalled | **31–36 %** (session 2's `p5b-fp16pc-profile`: 28–32 %) | **0 %** |

  A ~46-token prefill costs **37 ms of GPU time, about a whole decode step**, because it is a forward pass that must read all
  6.46 GB of weights (roofline 27.6 ms, §3.1) whether it carries 1 token or 46: prefill this short is memory-bound too, and it
  runs without CUDA graphs. Folded into a decode step (chunked), the same prefill adds ~3–4 ms (42.6–44.1 vs 39.5–39.8 ms).
  That is the mechanism, measured.
- **Why my prediction (±10 %) was wrong:** I counted prefill *tokens* (43 is small, so I expected nothing to gain). The cost
  was the *number of separate steps that stall everyone*, and each one costs a weight read however short the prefill is.
- **At 16 req/s** (`p5c-fp16pc-chk-profile-r16`) 15 of 16–18 forwards per window are mixed (87–95 % of GPU busy time), with
  ~170 tokens and ~90 decode rows each, 71–76 ms of GPU time. Attention's share of forward GPU time grows from 9.5–9.9 % at
  8 req/s to 21.6–22.7 % (more and longer KV reads per step), and the GPU is *less* busy: HTA idle 27.4–34.5 % vs 20.6–21.8 %
  at 8 req/s, 97–98 % of it host wait. vLLM V0 replays CUDA graphs only for decode-only steps; a mixed step launches its ~340
  kernels one by one from the CPU. The trace shows it: CPU `cudaLaunchKernel` calls per GPU kernel are 0.24–0.35 at 8 req/s
  (most kernels come from graph replays) and 0.77–0.86 at 16 req/s (4 667–4 689 launches for 5 425–6 067 kernels;
  `hta/kernel_busy.json`). Chunked prefill trades the
  prefill stall for eager-launch overhead, which becomes the next bottleneck (§11).
- **Session-3 predictions** (notes §10, committed before `p5c` ran): kernel mix nearly unchanged at 8 req/s ✓ (GEMMs 80–84 % vs
  85–86 % of forward GPU time; I had predicted 70–80 %, a range slightly low for both); GPU idle 18–28 % ✓ for chunked
  (20.6–21.8 %), marginal for the anchor (26.8–28.9 %), host wait ≥ 90 % ✓ (94–96 %); "fewer forward passes per output token
  with chunking" ✗ (31–34 → 36–37 forwards per window, each serving fewer rows because fewer requests are in flight; the
  measurable mechanism is the prefill-only forwards, 11–13 → 0); at 16 req/s attention 10–14 % ✗ (21.6–22.7 %), GEMMs ≥ 65 % ✓
  (67.0–68.5 %), GPU busier than at 8 req/s ✗ (less busy: eager mixed steps).

### 5.5 Bottleneck 2: the GPU still waits for the CPU
HTA idle time in the profiled windows: 24.3–25.8 % (FP16 + cache) and 20.5–22.1 % (INT4), **95 % of it "host wait"**:
the GPU had finished and the CPU had not yet launched the next step (`p5b-*-profile`, evidence only: the profiler adds
CPU work, P95 TPOT in those runs is 495–647 ms). Session 1 saw the same (18.9–20.9 %, `p5-fp16pc-profile`). vLLM V0 runs the
scheduler, the Python model runner and the detokeniser between steps on one CPU thread; Kaggle's few vCPUs also run our
client (two processes) and telemetry. Session 3: 26.8–28.9 % (anchor) and 20.6–21.8 % (chunked) at 8 req/s, 27.4–34.5 % at
16 req/s (§5.4). This is the next bottleneck after the step itself (§11).

### 5.6 The power cap
Every busy telemetry sample in session 2 shows throttle reason 4 (software power cap), at ~68 W of 70 W; busy SM clock
945–1 050 MHz under vLLM load (evidence file, "GPU clocks"). The card is always power-limited when busy, so anything that
does more arithmetic per token (dequantisation) also costs clock.

## 6. Quality and the output-length guard (SPEC 5.4, U8)
Reference: P3 `p3-baseline-svc/20261109T184653-9bc91b5`, chrF++ 42.918, BLEU 18.196, mean n_out 69.0, cap-hit 0.
- **vLLM FP16**: chrF++ 42.89 (−0.03), mean n_out 68.9 (−0.2 %), cap-hit 0; 94.0 % of outputs identical
  (`p5b-fp16pc-svc`).
- **INT4-AWQ**: chrF++ **41.43 (−1.49)**, BLEU 17.07 (−1.13), mean n_out **67.5 (−2.2 %)**, cap-hit **0** (`p5b-int4pc-svc`;
  all 16 INT4 sweep runs: n_out 68.0–68.1, cap-hit 0). **The guard is not triggered** (cap-hit +0 pp ≤ 2 pp; n_out −2.2 %
  within ±10 %), so tokens/s comparisons stand; this note still leads with users and requests/s.
- Only **4.5 %** of INT4 outputs equal the reference text: 4-bit weights change the argmax at some step in almost every
  sentence, but mostly in small ways. Example (`test-000000`): the reference writes the philosopher Fichte in Devanagari,
  "फिचे"; INT4 writes "फichte", switching to Latin script mid-word. The rest of the sentence is identical.
- **HF on the same card**: 100 % identical to P3, chrF++ 42.918 (`p5b-hf-svc`): the measurement path reproduces P3 exactly.

## 7. Cross-session repeat (different cards; not a pair)
FP16 prefix off: session 1 relaxed 35 users (bracket 3.5–4.0 req/s, `p5-fp16-sweep-relaxed`), strict "40, upper bracket
open" (`p5-fp16-sweep-strict`); session 2 **50 users** (`p5b-fp16-sweep-*`). Batch-1 step 41.7–42.8 vs 28.5 ms. Same
direction and the same TPOT-bound mechanism, scaled by the card (§2). FP16 + cache: session 1 passed at 8 req/s and its
upper bound was never validly measured (client send lag); session 2 closes it at 100 users. The client changed between
the sessions (httpx in session 1, aiohttp with 2 workers in session 2, notes §8); the timestamps it records are the same.

## 8. Comparison with the previous phases (F5; cards differ, SPEC 7.2)

| step | strict (users) | relaxed (users) | out tok/s at relaxed capacity | card |
|---|---|---|---|---|
| baseline `hf_sequential` (replay) | 0.243 (`p3-baseline-replay`) | 1.247–1.375 (`p4-baseline-replay`, (iii)+(iv) range) | 9.39 (derived: 0.136 req/s × 69.0) | GPU-32471e19 (service times) |
| O1 dynamic(16, 0) | < 0.5, censored (`p4-o1-dyn16-censored`) | 6.0 (`p4-o1-dyn16-sweep`), ×4.4–4.8 | 41.3, ×4.4 | GPU-a0ffb577 |
| O2 vLLM FP16 | 50 (`p5b-fp16-sweep-strict`) | 50, ×8.3 | 316, ×7.7 | GPU-6326f303 |
| + prefix caching | 100, ×2.0 | 100, ×2.0 | 561, ×1.8 | GPU-6326f303 |
| + INT4-AWQ | 70, ×0.7 | 70, ×0.7 | 407, ×0.73 | GPU-6326f303 |
| ablation: + chunked prefill (on + prefix) | 180, ×1.8 | 180, ×1.8 | 793, ×1.4 | GPU-6326f303 |

Roofs of the other cards: P3 `p3-roofs/20261109T184640-9bc91b5` (copy 239.2 GB/s), P4 batch B
`p4-roofs/20261110T083305-afff406`; session 2 above. Card speed differences of up to ~1.5× (§2) cannot explain the
**O1 → O2 step (relaxed ×8.3, strict from censored to 50 users)**; within-session pairs carry the P5 claims.
Strict headline, baseline → best measured: **0.243 → 180 users per T4** (≥ 160 robust, §9.1).

## 9. Disclosures and threats to validity
1. **Finite horizon at high rates.** A sweep trace has 225 requests (the manifest holds 265, SPEC 7.1 needs ≥ 200
   measured), so at 18 req/s the measured window is ~12 s and a run may end before the batch reaches steady state. Splitting
   each bracket run's measured requests by send time (evidence, "finite-horizon check"): the second half's P95 TPOT is
   higher than the first half's in every run, by 0.4–12.7 ms for the FP16 configurations and 10.9–38.4 ms for INT4. At the chunked
   capacity point (18 req/s) the second half's P95 TPOT is **99.1, 101.5, 103.1 ms**: that point is on the SLO edge, and a longer
   trace would probably put the capacity between 16 and 18 req/s. 16 req/s passed with margin in the sweep (82 ms) and in all
   three saturation runs (84–88 ms, 265 requests). Robust statement: **≥ 160 users; 180 by the SPEC protocol.** The same effect
   is smaller at the other capacities (INT4 7 req/s: second half 89.7–95.1 ms, still passing).
2. **The best configuration's profile ran in a third session, on a third card** (`p5c`, `GPU-00e9fc92`; approved by the
   student). Its capacity comes from session 2; its profile and the anchor it is compared with come from session 3, so the
   profile pair shares a card. The session-3 anchor reproduces session 2's FP16 + cache profile (prefill-only forwards
   37.1–37.3 vs 36.4–37.2 ms; decode-only 43.3–47.1 vs 40.5–43.1 ms), and the two cards' roofs agree within 3 % (copy 234.0–239.2 vs 234.1–235.2 GB/s).
   `hta/forward_breakdown.csv` was added on the Mac by `llmserve analyze` from the traces (kept locally, not committed); the
   HTA CSVs are the ones written on Kaggle (a Mac re-run differs only in the last digit of one float).
3. **Profiled runs** inflate latency (P95 TPOT 495–647 ms): used only for kernel shares and idle causes.
4. **The INT4 checkpoint** was quantised by its author (AutoAWQ, group 128); a different calibration set could change quality,
   not the kernel's cost.
5. **Cross-phase comparisons** (baseline, O1 vs O2) cross cards; the baseline's relaxed capacity is a range; the baseline's
   tokens/s is derived (λ × reference n_out), not measured.
6. **The O1 and baseline numbers were measured with the httpx client**, P5 session 2 with the aiohttp client (2 workers); both
   record the same timestamps and pass the same send-lag check.

## 10. Hypothesis verdicts (SPEC §2)
- **H1 (decode is memory-bound at B = 1):** confirmed again, tightest so far: vLLM FP16 step 28.5 ms = **1.03×** the
  weight-read time on this card's roof; HF 1.42× (`p5b-fp16pc-svc`, `p5b-hf-svc`, `p5b-roofs`).
- **H3 (continuous batching + paged KV beats our request-level batching): confirmed.** Strict: censored < 0.5 users (O1)
  → **50 users** (vLLM FP16, no prefix cache); relaxed: 6.0 → 50. Mechanism: no head-of-line blocking (P95 TTFT ≤ 0.35 s at
  vLLM's first failing point vs O1's 1.66 s median P95 at 0.05 req/s), no padding, and CUDA graphs (batch-1 step 28.5 vs 39.1 ms,
  same card). Cross-card (O1 on `GPU-a0ffb577`).
- **H4 (prefix caching lowers P50 TTFT under load): confirmed**, same card: P50 TTFT at 4 req/s 141 → 69 ms, hit rate 0.84,
  and capacity ×2.0 (50 → 100 users) because shorter prefills stall the decodes less.
- **H5 (INT4 is a memory lever; raises capacity more for LLM-L than LLM-S; batch-1 may not improve):**
  - memory lever: **confirmed** (weights 6.02 → 2.14 GiB, KV 3 428 → 5 698 blocks);
  - "batch-1 latency may not improve": **refuted** (it improves 1.7×: 29.0 → 17.3 ms);
  - capacity for LLM-S: **refuted in the strong sense: INT4 lowers it** (100 → 70 users, same card), because capacity is set
    by the step time under load (§5.1) and the AWQ kernel's step grows 1.8× faster per stream (§5.3), while the KV cache is
    4–11 % full at capacity (§4.5). Whether INT4 helps LLM-L, where FP16 barely fits and KV *does* bind, is P7's question;
    this result predicts that on a T4 the AWQ slope will cap INT4 replicas there too (a prediction for H6).

## 11. The next bottleneck
The capacity of every configuration is the point where the **decode step under load** reaches 100 ms per token. In the
best configuration (FP16 + prefix cache + chunked prefill) the step costs ~23 ms plus **~1.0 ms per concurrent stream**, and
the GPU is idle ~25 % of the time waiting for the host (§5.5). The next levers, in order of expected size (predictions):
1. **CPU-side step overhead, made worse by chunking:** at the best configuration's operating load nearly every step is mixed,
   and V0 runs mixed steps without CUDA graphs: GPU idle 27–35 % at 16 req/s, 97–98 % host wait (§5.4, profiled). Fewer
   client/telemetry processes on Kaggle's vCPUs, vLLM's multi-step scheduling, or an engine that graphs mixed steps (V1)
   would shorten each step without touching the GPU.
2. **Attention over the paged KV** (9.5–9.9 % of forward GPU time at 8 req/s, 21.6–22.7 % at 16 req/s): the part of the
   per-stream slope that grows with N and context.
3. For **P6**, Whisper will run on the same GPU and its encoder steps will lengthen or interleave with the LLM's decode steps,
   so the TPOT bound will bind earlier; the per-stream slope measured here is the input for that prediction.
4. For **P7**, INT4 on the T4 is slower than FP16 under load for LLM-S; for LLM-L the FP16 model does not fit on one T4, so the
   comparison is INT4 replicas vs FP16 tensor parallelism, and the AWQ slope (§5.3) is the number to carry into that
   prediction.

**Recommendation for P6/P7 (a decision for the student and guide):** use FP16 + prefix cache + chunked prefill as the "best
LLM-S configuration" baseline, with the §9.1 horizon caveat.
