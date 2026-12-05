# P4 analysis: our own request batching (O1). The weights are shared, the waiting is not

**Configuration:**
- `hf_batched`, our own batched greedy decode loop on `transformers` (eager PyTorch, SDPA attention, left-padded
  prefill, KV cache);
- request-level batching: a batch runs to completion and no request can join it;
- two policies:
  - **dynamic(max 16, wait 0 ms):** when the GPU frees up, everything waiting (up to 16) runs as one batch;
  - **static(B = 16, timeout 2 s):** requests are grouped on arrival, and a group closes at 16 requests or 2 s after
    its first arrival;
- LLM-S = `meta-llama/Llama-3.2-3B-Instruct` FP16 @ `0cb88a4`;
- baseline = P3's `hf_sequential` (one request at a time);
- Kaggle, 1× Tesla T4 used (both sessions had two T4s; `cuda:0` only);
- batch A (code `7af9183`) on card `GPU-0c2ab7e1`; batch B (code `afff406`) on card `GPU-a0ffb577` (§2).

**Where the numbers come from:**
- run IDs are given inline;
- every derived number is recomputed from committed run directories by [`p4_evidence.py`](p4_evidence.py), whose
  output is committed as [`P4-batching-evidence.txt`](P4-batching-evidence.txt);
- predictions are marked **(prediction)**;
- the implementation and planning notes are in [`docs/notes/P4-batching.md`](../notes/P4-batching.md).

---

## 0. Results in five lines
1. **Relaxed tier (P95 TTFT ≤ 5 s):** dynamic batching serves **6.0 users per T4** (real sweep, bracket 0.6–0.7
   req/s). Static batching serves **3.0 users**. The baseline serves **1.36 users** (trace replay; its end-to-end
   check failed, see §4.4). So dynamic batching gives **4.4×** the baseline, and 4.9× if the baseline is held to the
   slower card of its check run.
2. **Strict tier (P95 TTFT ≤ 1 s), the headline:** **no gain.** Both policies are "< 0.05 req/s (< 0.5 users),
   censored" (median P95 TTFT 1.66 s and 2.22 s). The baseline is 0.243 users. Request-level batching can't help a
   request that arrives while a batch is running: it waits for the whole batch (head-of-line blocking).
3. **H1 confirmed** (B = 1 step 1.30× the weight-read time). **H2 refuted, narrowly:** decode tokens/s rise
   **9.87×** from B = 1 to B = 32 (needs ≥ 10×).
4. **Where a decode step goes (profile):**
   - the weight GEMMs take 27.7–28.1 ms at every batch size, which is the weight-read roofline: batching shares
     the weights as intended;
   - what grows with B is the attention path's copies of the KV cache, **+1.66 ms per sequence**, about 9× the bytes
     of the KV cache itself;
   - on top, ~5–8 ms per step the GPU waits for the CPU to launch ~1 400 kernels.
5. **Prediction worked:**
   - the batching simulator, refitted on batch A, predicted both sweeps' paths and capacities exactly;
   - it predicted every swept P95 TTFT within −4 % to +9 %;
   - its first, roofline-only version had been 17 % too optimistic.

---

## 1. What ran

| Experiment | What it is | Runs |
|---|---|---|
| `p4-roofs` | copy bandwidth and FP16 matmul roofs, once per session | `20261110T064938-7af9183` (card 0c2ab7e1), `20261110T083305-afff406` (card a0ffb577) |
| `p4-batchbench` | offline batch-size lever, B = 1…64, 3 repeats (AC2) | `20261110T065224-7af9183` |
| `p4-baseline-validation-relaxed` | the baseline's relaxed-tier (b) check run, 0.136 req/s, 100 measured | `20261110T065841-7af9183` |
| `p4-baseline-replay` | trace replay of the baseline at both tiers (no GPU) | `replay.json` (code `babe8fe`, clean tree) |
| `p4-o1-bringup` | diagnostic: dynamic(16, 0) at 0.4 req/s, 3 × 50 measured | `20261110T071435-7af9183`, `…071814…`, `…072154…` |
| `p4-o1-dyn16-sweep` | relaxed-tier sweep, dynamic(16, 0), n = 225 (202 measured) per run | 11 runs, 0.2 – 0.8 req/s (§4.2) |
| `p4-o1-static16-sweep` | relaxed-tier sweep, static(16, 2 s) | 8 runs, 0.2 – 0.4 req/s |
| `p4-o1-dyn16-censored`, `p4-o1-static16-censored` | censored strict test, `text-r0.05-n70-s1`, 3 runs each | §4.3 |
| `p4-o1-dyn16-profile` | dynamic(16, 0) at 1 req/s with a 3 s torch.profiler window (evidence only) | `20261110T111715-afff406`, `…111906…`, `…112102…` |

- **Run health:**
  - every load run has send-lag P99 ≤ 1.30 ms (limit 10 ms) and success 1.0;
  - no sweep run was early-stopped;
  - the T4 smoke check (our B = 1 decode loop equals `generate`) passed in batch B ("2 passed"). Batch A had lost
    it to a quoting bug in the batch driver (note §6).
- **GPU time:** batch A 06:45–07:25 UTC and batch B 08:28–14:26 UTC, plus setup.
  - The student's quota page shows 11.3 h used this week. Minus P2 (0.58 h) and P3 (~4.35 h, partly an estimate),
    that leaves **P4 ≈ 6.4 GPU-h** of the 8 h budget.
  - Before batch B, its cost was predicted at 5.9 h; the log shows ~6.0 h plus setup.

---

## 2. Two sessions, two cards, and their roofs
Kaggle hands out a different physical T4 almost every session. P3 showed that two T4s can run at very different
clocks under the same 70 W power cap, so every comparison names its card (SPEC §7.2).

| Card | Used for | Copy BW | Sustained FP16 | Busy SM clock |
|---|---|---|---|---|
| P3 card A, `GPU-32471e19` | baseline service times (replay inputs) | 239.2 GB/s (`p3-roofs/20261109T184640-9bc91b5`) | 24.2 TFLOP/s | 1110–1125 MHz (`p3-baseline-svc`, 3 runs) |
| `GPU-0c2ab7e1` (batch A) | batchbench, baseline (b), bring-up | 235.4 GB/s (`p4-roofs/20261110T064938-7af9183`) | 21.4 TFLOP/s | 615 MHz in (b) (`20261110T065841-7af9183`) |
| `GPU-a0ffb577` (batch B) | both sweeps, censored tests, profile | 235.2 GB/s (`p4-roofs/20261110T083305-afff406`) | 21.0 TFLOP/s | |

- **Memory bandwidth is the same within 2 % on all three cards.** Decode reads memory, so per-token speed should
  agree within a few % (§4.4 measures 6 %).
- **What differs is the clock under the power cap.** That matters for compute-bound work (prefill) and for how
  fast the CPU-fed kernel stream drains.
- **The comparison crosses cards: O1 on card a0ffb577, the baseline's capacity from card A.** §4.5 bounds the
  effect.

---

## 3. Predictions (made before the measurements they predict)

### 3.1 What batching should do to one decode step (roofline)
One decode step for B sequences reads every weight once (6.43 GB) plus each sequence's KV cache, and does
2 × 3.21 G FLOP per sequence:

    time(B) ≥ max( (W + B·ctx·kv) / BW ,  2·N·B / F )
    W = 6.43 GB, kv = 114 688 B per token of context, BW = 235.4 GB/s, F = 21.4 TFLOP/s (sustained)

- At B = 1, ctx ≈ 255: 27.3 ms of weight reading, 0.12 ms of KV and 0.3 ms of math. **Memory-bound, by far.**
- At B = 64 (ctx ≈ 285): 27.3 + 8.9 ms of bytes against 19.2 ms of math, so still memory-bound. Compute would only win above
  **B ≈ 170** (the crossover).
- **Prediction:** the step time stays almost flat up to B = 64 (27 → 36 ms), so tokens/s grow almost linearly with B.
  H2's ≥ 10× by B = 32 should be easy (the roofline says ~28×).

### 3.2 What batching should do to capacity (queueing)
At the relaxed tier, the P3 baseline is limited by queueing: one request occupies the GPU for ~2.8 s. Request-level
batching lets a queue of waiting requests run together in one pass, but a batch lasts as long as its *longest*
output (~100+ tokens × ~40 ms ≈ 4–5 s). A request that arrives during a batch waits for all of it.

- **Prediction:**
  - the relaxed capacity rises several-fold;
  - the strict tier does not move, because at 0.05 req/s the P95 comes from requests that arrive during someone
    else's batch.
- To put numbers on this, a discrete-event simulator ran the server's own policy code on a virtual clock
  (note §5). Its predictions are on record before each batch (`docs/notes/P4-batchsim-pre-batch{A,B}.json`):

| | before batch A (roofline + B = 1 overhead) | before batch B (refit on batch A) |
|---|---|---|
| dynamic(16, 0), relaxed | 11.8 users | **6.59 users** (sweep path: 6.0) |
| static(16, 2 s), relaxed | 4.9 users | **3.42 users** (sweep path: 3.0) |
| strict tier | unchanged, ~0.25 users | censored, P95 at 0.05 req/s 1.27 s (dynamic) / 2.22 s (static) |
| bring-up P95 TTFT | 3.53 s | (in-sample) |

---

## 4. Measurements

### 4.1 The batch-size lever (AC2, F1): the step grows far faster than the roofline
`p4-batchbench/20261110T065224-7af9183`, all rows active, median of 3 (min–max in the evidence file); roofs from the
same card:

| B | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| step (ms) | 35.5 | 36.4 | 40.6 | 49.8 | 73.6 | 115.0 | 196.5 |
| roofline (ms, prediction) | 27.4 | 27.5 | 27.8 | 28.4 | 29.5 | 31.7 | 36.2 |
| measured ÷ roofline | 1.29 | 1.32 | 1.46 | 1.75 | 2.49 | 3.62 | 5.43 |
| decode tokens/s | 28.2 | 54.9 | 98.6 | 160.6 | 217.3 | 278.3 | 325.7 |
| useful tokens/s (whole batch) | 27.2 | 47.6 | 78.3 | 59.8 | 70.9 | 85.0 | 98.1 |
| padding + idle-slot waste | 0 % | 3 % | 3 % | 30 % | 31 % | 31 % | 31 % |
| peak memory (MB) | 6 198 | 6 241 | 6 310 | 6 565 | 6 994 | 7 851 | 9 565 |

![F1](../../report/figures/F1_batch_p4-batchbench_20261110t065224-7af9183.png)

- **H1:** 35.5 ms ÷ 27.3 ms = **1.30×** (limit 1.5×).
- **H2:**
  - step time does grow sub-linearly: 32 sequences cost 3.24× one sequence, not 32×;
  - but tokens/s rise only **9.87×** from B = 1 to B = 32, so H2 is refuted;
  - the roofline said ~28×.
- **The fit:**
  - a least-squares fit gives step = 31.3 + 0.51·B + 0.0073·B·ctx ms;
  - each sequence costs **7.3 µs per token of context per step**;
  - reading that token's KV once takes 0.49 µs, so the measured cost is **15×** the minimum. §5.3 shows where it goes.
- **Useful tokens/s collapse at B = 8.** The benchmark's sample set has one long output (169 tokens). Every batch
  that contains it computes 169 steps for everyone, and 30 % of the computed tokens are padding or finished rows
  (idle slots). That is request-level batching's waste in its purest form (AC4).
- **No OOM up to B = 64** (9.6 GB). Memory is not the limit here.
- **Determinism:** output *lengths* were identical across the 3 repeats at every B (the benchmark records lengths,
  not token ids, so this is the check it supports).

### 4.2 The capacity sweeps (AC3, relaxed tier)
SPEC §7.3 sweep: double from 0.2 req/s, bisect, then confirm the two bracketing points with 3 runs each. Each run has
225 requests (202 measured). Card a0ffb577. Medians over runs:

| λ (req/s) | users | dynamic(16, 0): P95 TTFT / TPOT, verdict | static(16, 2 s): P95 TTFT / TPOT, verdict |
|---|---|---|---|
| 0.2 | 2 | 2.90 s / 43 ms, pass (1 run) | 3.91 s / 44 ms, pass (1 run) |
| 0.3 | 3 | | **4.30 s** / 45 ms, pass (3 runs: 4.58, 4.30, 4.21) |
| 0.35 | 3.5 | | 5.27 s / 45 ms, fail (3 runs: 5.32, 5.27, 5.25) |
| 0.4 | 4 | 3.88 s / 47 ms, pass (1 run) | 5.27 s / 46 ms, fail (1 run) |
| 0.6 | 6 | **4.36 s** / 51 ms, pass (3 runs: 4.36, 4.39, 4.32) | |
| 0.7 | 7 | 5.20 s / 51 ms, fail (3 runs: **4.74**, 5.26, 5.20) | |
| 0.8 | 8 | 5.92 s / 52 ms, fail (3 runs) | |

![F2](../../report/figures/F2_latency_kaggle_meta-llama-llama-3-2-3b-instruct.png)

- **Capacity:**
  - dynamic: **0.6 req/s = 6.0 users** (bracket 0.6–0.7);
  - static: **0.3 req/s = 3.0 users** (bracket 0.3–0.35).
- **Stability:** the highest offered rate that stayed stable (no early stop, success ≥ 99 %) was 0.8 req/s for
  dynamic and 0.4 req/s for static. These are the highest rates tested; neither sweep went higher.
- **Why the 3-run confirmation matters.** At 0.7 req/s dynamic's first run passed (4.74 s). The two confirmation
  runs failed (5.26, 5.20 s), and the median decides: P95 of 202 requests is a noisy statistic near the knee.
- **TPOT stays far below its 100 ms bound** (43–52 ms). TTFT is what limits capacity.

### 4.3 The strict tier: censored strict test (AC3)
3 runs on `text-r0.05-n70-s1` (λ = 0.05 req/s = 0.5 users, about 2× the baseline's strict capacity):

| | P95 TTFT per run | median | result |
|---|---|---|---|
| dynamic(16, 0) | 1.656, 1.530, 1.683 s | 1.656 s | **< 0.05 req/s (< 0.5 users), censored** |
| static(16, 2 s) | 2.209, 2.220, 2.222 s | 2.220 s | **< 0.05 req/s (< 0.5 users), censored** |

- **Both fail the 1 s bound**, so no strict sweep is needed (SPEC §7.3 v1.4). This is a measured negative result.
- **Static is worse by construction.** A lone request waits for its group to close, so idle arrivals see
  TTFT P50 2.14 s: the 2 s timeout plus prefill.

![F3](../../report/figures/F3_capacity_kaggle_meta-llama-llama-3-2-3b-instruct.png)

### 4.4 The baseline's relaxed tier (AC3): replay, and a check run that missed
- **The replay:** SPEC §7.5 replay at the relaxed tier, with the same inputs and calibration as P3, gives
  **0.136 req/s = 1.36 users**. The three input variants of (iii) span 1.1 %. *(P8 update: spec v1.5 added variant
  (iv) to `p4-baseline-replay/replay.json` in P5, at 1.247 users; the (iii)+(iv) range is **8.3 %**, still within
  ±10 %, and the regenerated `P4-batching-evidence.txt` prints it. The outcome and label below are unchanged.)*
- **The (b) check run** (`20261110T065841-7af9183`, 0.136 req/s, card 0c2ab7e1) measured P95 TTFT **6.45 s**
  against the replay's 4.87 s: **−24.6 %**, outside the ±20 % tolerance.
- **Why:**
  - the structure check (i) replays (b)'s own service times and gives 6.4539 s against 6.4538 s measured. The server
    *is* the FIFO single-server queue the replay assumes;
  - what differed is the service times. On this card every request ran a median **6.7 % slower** than P3's inputs
    (S_real/S: P10 1.01, P90 1.23);
  - output lengths were identical (120/120), so this is speed, not different text;
  - per-token time was also more spread out: TPOT 41–72 ms against 39–40 ms on P3's card.
- **The cause is the power cap.** The card ran at a busy SM clock of **615 MHz** at ~65 W, against 1110–1125 MHz
  on P3's card A (`p3-baseline-svc/20261109T184653-9bc91b5`, `…190025…`, `…191357…`). Half the clock costs only ~6–7 % here, because B = 1 decode waits on memory, not on arithmetic
  (H1 seen from the other side).
- **Why 6.7 % slower becomes 25 % worse.**
  - Near the knee the queue amplifies service-time errors. Scaling every P3 service time by 1.03 raises the
    replayed P95 from 4.78 s to 5.24 s; by 1.065, to 5.77 s;
  - roughly 3× amplification: a P95 TTFT is mostly waiting, and waiting grows like 1/(1 − ρ).
- **Outcome under SPEC §7.5:**
  - (i) passes;
  - (ii) fails;
  - (iii) range 1.1 % (within ±10 %); with (iv), added in P5 under spec v1.5, the range is 8.3 % (still within).
  - label **"trace-replay (calibrated); end-to-end check failed by −1.585 s (−24.6 %)"**: reportable, not
    "validated".
- **A blind spot of check (iii):** its third variant uses (b)'s own *idle-start* factors (k_S 1.052). At this load
  most requests queue, and queued requests use the uncorrected inputs. So (iii) cannot see a card that is slower
  overall. A direct sensitivity run: with every service time 6.7 % slower, the relaxed capacity would be
  **1.23 users** (evidence file).

### 4.5 Comparison: best setting vs baseline (AC3)

| | strict capacity | relaxed capacity | output tokens/s at relaxed capacity | highest stable λ tested | n_out mean / cap-hit (SPEC §5.4) |
|---|---|---|---|---|---|
| baseline `hf_sequential` | 0.243 users (replay, validated; card A) | 1.36 users (replay, e2e check failed; 1.23 at the (b) card's speed) | 9.4 (derived: λ × reference n_out 69.0) | 0.136 req/s measured; saturation 1/E[S] = 0.361 req/s (prediction) | **69.0 / 0 %** (reference, `p3-baseline-svc/20261109T184653-9bc91b5`) |
| **dynamic(16, 0)** | < 0.5 users (censored) | **6.0 users** (sweep) | **41.3** (measured, 3 runs) | 0.8 req/s | 70.1 / 0 % (+1.6 %; limits ±10 %, +2 points) |
| static(16, 2 s) | < 0.5 users (censored) | 3.0 users (sweep) | 20.8 (measured, 3 runs) | 0.4 req/s | 70.0 / 0 % (+1.4 %) |

- **Relaxed gain:**
  - **4.4×** in users (6.0 ÷ 1.36), or 4.9× against the baseline at the slower card's speed;
  - **4.4×** in output tokens/s at capacity (41.3 ÷ 9.4; static 2.2×).
- **Cross-card disclosure:**
  - O1 ran on card a0ffb577 (roofs 235.2 GB/s, 21.0 TFLOP/s);
  - the baseline's service times came from P3's card A (239.2 GB/s, 24.2 TFLOP/s), and its check run from card
    0c2ab7e1 (235.4 GB/s, 21.4 TFLOP/s);
  - the 1.23–1.36 range above covers the measured speed difference.

---

## 5. Explanation: the bottlenecks, with evidence

### 5.1 Bottleneck 1 (sets the capacity at both tiers): head-of-line blocking
The server's batch log records every batch's start, end and members. The F-HoL figure and
`figures.hol_table` split each request by whether a batch was running when it arrived:

| run set | arrivals that found the GPU busy | TTFT P95 if busy | TTFT P50 if idle | median wait for the running batch | GPU busy |
|---|---|---|---|---|---|
| dynamic, 0.6 req/s (capacity, 3 runs) | 586/606 = **97 %** | 4.38 s | 0.13 s | 1.74 s | 93 % |
| dynamic, 0.8 req/s (3 runs) | 99 % | 5.96 s | 0.13 s | 2.15 s | 97 % |
| dynamic, 0.05 req/s (censored) | 15/150 = 10 % | 3.81 s | 0.14 s | 2.18 s | 13 % |
| static, 0.3 req/s (capacity) | 54 % | 4.85 s | 2.14 s | 1.64 s | 61 % |

![HoL](../../report/figures/HoL_p4-o1-dyn16-sweep_20261110t090827-afff406.png)

- **Arriving at an idle GPU costs 0.13 s (one prefill).** Arriving during a batch costs the rest of that batch:
  median 1.7–2.2 s, up to ~4 s.
- **Strict tier:**
  - at 0.05 req/s only 10 % of requests arrive during a batch;
  - but with 50 measured requests the P95 is roughly the 3rd-worst, and that is one of the blocked ones;
  - so the P95 TTFT (1.66 s) is a *waiting* time. No batch policy that refuses to admit requests to a running batch
    can fix it.
  - This is the H3 mechanism, measured. Continuous batching (P5) admits a request at the next decode step.
- **Relaxed tier:**
  - at capacity the GPU is busy 93 % of the time and nearly every request waits;
  - the capacity stops where the waiting time's P95 reaches 5 s;
  - batching raised the capacity because it drains the queue several requests at a time (mean batch 2.4 at
    0.6 req/s, max 7), not because any single request got faster.

### 5.2 Bottleneck 2 (sets each step's floor): reading the weights, now shared
From the profiled runs (`hta/step_breakdown.csv`, written by `llmserve analyze`; GPU kernel time per decode step,
medians):

| decode step | B = 2 | B = 4 | B = 5 | B = 6 |
|---|---|---|---|---|
| weight GEMMs (ms) | 27.7 | 27.8 | 27.9 | 28.1 |
| attention + copy + cat (ms) | 3.8 | 8.0 | 9.4 | 10.4 |
| other kernels (ms) | 2.3 | 2.3 | 2.4 | 2.5 |
| kernels per step | 1 376 | 1 404 | 1 404 | 1 404 |

- **The GEMM time doesn't move with B, and it equals the weight-read roofline** (27.3 ms at 235 GB/s): the matmuls
  stream the weights at full bandwidth.
- **This is what batching was supposed to do,** and it does it: the 6.43 GB are read once per step whether 2 or 6
  sequences ride along.
- **It also sets the floor:** no step can be shorter than ~28 ms, so TPOT ≥ 28 ms and a 100-token batch lasts
  ≥ 2.8 s. Only fewer weight bytes (INT4, P5) can lower that floor.

### 5.3 Bottleneck 3 (why H2 falls short): the attention path copies the KV cache, every step
- **Growth:** attention + copy + cat kernels grow **1.66 ms per added sequence** (least squares over B = 2…6).
- **The arithmetic:** at the sweeps' median context (279 tokens), one sequence's KV cache is 279 × 114 688 B
  = 32 MB. Reading it once at 235 GB/s takes 0.14 ms. Eager `transformers` moves far more than that every step:
  - **cache concatenation** (`torch.cat`, the `CatArrayBatchedCopy` kernels): the new token is appended by copying
    the whole cache: read 1× + write 1×;
  - **GQA expansion** (`direct_copy` kernels): Llama-3.2-3B has 8 KV heads for 24 query heads. SDPA wants them
    expanded, so K and V are read and written out 3× wider;
  - **attention** (`fmha_cutlassF…MemEffAttention`) then reads the expanded 3× copy.
- **Total:** ≈ 2 + 4 + 3 = **9×** the cache, 288 MB per sequence per step, which is **1.22 ms at 235 GB/s
  (prediction)** against **1.66 ms measured**. The rest is these kernels running below peak bandwidth.
- **The same mechanism explains the batchbench fit** (7.3 µs per sequence-token = 15× the minimum, measured at
  larger B). This, not the weights, is what stops tokens/s from scaling: at B = 32 the per-sequence term of the fit is ~83 ms,
  about 3× the weight read.
- **Next phase:** paged attention (vLLM, P5) reads the KV cache in place, with GQA-aware kernels and no concatenation.

### 5.4 Bottleneck 4: the CPU can't feed the GPU fast enough at small B
- **Inside the window the GPU idled ~40 % of the time,** 94–95 % of it "host wait" (HTA). The profiler itself slows
  the CPU side (profiled TPOT 180–247 ms against ~51 ms unprofiled), so that fraction is inflated and not quoted as a
  property of the server.
- **An unprofiled estimate.** The sweeps' own batch log gives the unprofiled server step per B:
  B = 2 39.1 ms, B = 4 44.1 ms, B = 6 48.8 ms. Subtracting the profiled kernel time at the same B (kernel
  durations are barely affected by the profiler) leaves **~5–8 ms per step of GPU idle (an inference)**.
- **The cause:** eager PyTorch launches ~1 400 kernels per decode step, each costing a few µs of Python and CUDA
  launch time. While the kernels are short (small B), the CPU is the slower side.
- **Consistent with it:** the server steps ~3.5 ms slower than the bare benchmark loop at B = 1 (38.5–39 ms against
  35.5 ms). The server's HTTP/asyncio thread competes with the decode thread for the Python GIL.
- **Fixes:** CUDA graphs or a compiled engine (vLLM, P5) remove this.

### 5.5 Static vs dynamic: the timeout is pure waiting
- **Static** sends a group to the GPU when it has 16 requests or 2 s after its first one. At these loads groups never
  fill (mean 1.4–1.8 requests), so nearly every group waits the full 2 s. Idle-GPU arrivals see TTFT P50 2.14 s
  against dynamic's 0.13 s.
- **Dynamic** never waits on purpose. It also batches more at the same load (mean 2.4 at 0.6 req/s), because
  everything that queued during the last batch goes into the next one.
- **The timeout has a sweet spot (simulator, prediction):**
  - a 1 s timeout forms smaller batches and saturates earlier (fails at 0.2 req/s);
  - a 4 s timeout leaves under 1 s of the 5 s budget (pass and fail alternate with load);
  - neither beats dynamic.

### 5.6 Waste (AC4): small at the operating point, large in the benchmark
- **At the sweep points,** padding plus idle slots are **1.5–11 %** of computed tokens. That's because batches are
  small: mean B 1.1–3.5 for dynamic, 1.4–1.8 for static.
  - Padding (prompts left-padded to the longest prompt) is 0.4–3.0 %. The shared few-shot prefix makes prompts
    similar in length.
  - Idle slots (rows that finished but keep being computed until the longest row ends) are 1.1–8.1 %, growing with
    load.
- **In the offline lever with larger batches (B ≥ 8), waste is 30–31 %.** It grows with B, because the longest
  output in a bigger batch is longer.
- **Continuous batching (P5) removes both:** finished rows leave and new requests take their slot.

---

## 6. Quality (AC5)
- **Method:** compare against P3's reference outputs (`p3-baseline-svc/20261109T184653-9bc91b5`, chrF++ 42.92 on
  the 265 test samples), on the *same samples* each run served.

| | chrF++ difference vs P3 outputs (per run: min / median / max) | outputs identical to P3 |
|---|---|---|
| dynamic sweep (11 runs) | −0.203 / −0.047 / +0.107 | 2 089 / 2 222 (94.0 %) |
| static sweep (8 runs) | −0.037 / +0.030 / +0.060 | 1 534 / 1 616 (94.9 %) |
| both censored tests (6 runs, batches of 1) | 0.000 | 150 / 150 each (100 %) |
| bring-up (3 runs) | +0.008 | 147 / 150 (98 %) |

- **The size of the change:** batching changes ~5–6 % of the translations, and chrF++ by at most ±0.2 points.
  Output lengths stay at the reference (n_out mean 70.0 against 69.0; cap-hit 0 %).
- **The explanation:**
  - with B = 1 (the censored runs) every output is identical to P3, so the decode loop itself is exact;
  - with B > 1 the matmuls run on different shapes, and padded rows change the attention masks. FP16 sums then
    accumulate in a different order;
  - when the top two logits are within rounding, greedy argmax flips, and the rest of that output diverges;
  - in both directions, with no systematic quality change.

---

## 7. The simulator: what predicting first taught us

| | prediction | measured | error |
|---|---|---|---|
| bring-up P95 TTFT (roofline + B = 1 overhead, before batch A) | 3.53 s | 4.21–4.24 s | −17 % |
| dynamic sweep P95 TTFT at 0.2 / 0.4 / 0.6 / 0.7 / 0.8 req/s (refit, before batch B) | 2.87 / 4.15 / 4.63 / 5.09 / 5.66 s | 2.90 / 3.88 / 4.36 / 5.20 / 5.92 s | −1 … +7 % |
| static sweep P95 TTFT at 0.2 / 0.3 / 0.35 / 0.4 req/s | 4.08 / 4.70 / 5.60 / 5.62 s | 3.91 / 4.30 / 5.27 / 5.27 s | +4 … +9 % |
| sweep capacities | 6.0 / 3.0 users | 6.0 / 3.0 users | exact |
| censored strict, dynamic / static | 1.27 / 2.22 s | 1.66 / 2.22 s | −23 % / 0 % |

- **Why the first version missed:** it assumed the overhead above the roofline is a constant. Batch A showed it grows
  with B (§5.3), and that the server is slower than the bare loop (§5.4).
- **The refit:** relative least squares on the batch-size benchmark, plus a constant server overhead taken from the
  bring-up's batch log. Out of sample it predicted every swept point within 9 %.
- **The one miss:** dynamic at 0.05 req/s. There the P95 is set by ~3 blocked requests per run, all starting on a
  cold GPU, and the model was fitted on warm steps (P3's idle-start effect, SPEC §7.5 step 2a).
- **The lesson:** a queueing model is only as good as its service-time model. That model has to be measured under
  the same conditions as the real server.

---

## 8. Hypothesis verdicts (SPEC §2)
- **H1 (decode is memory-bound): confirmed.**
  - B = 1 step 35.5 ms = 1.30× weight bytes ÷ measured bandwidth;
  - independently, the weight GEMMs take 27.7–28.1 ms per step, at the 27.3 ms roof;
  - halving the SM clock (615 against 1110–1125 MHz) slowed B = 1 serving by only ~6–7 % (§4.4).
- **H2 (batching amortises weight reads, ≥ 10× tokens/s by B = 32): refuted, narrowly (9.87×).**
  - The mechanism H2 names is confirmed: the weight read is shared (GEMM time flat in B).
  - The ≥ 10× fails because eager attention moves ~9× the KV cache per sequence per step (§5.3), so the step grows
    1.7–2.5 ms per sequence instead of ~0.1 ms.
  - The hypothesis holds for the hardware, not for this software stack.
- **H3 (continuous batching beats request-level batching): not tested yet (P5).** P4 measures the two mechanisms H3
  names:
  - head-of-line blocking: 97 % of arrivals wait a median 1.74 s for the running batch at capacity, and the strict
    tier is censored for both policies;
  - padding / idle slots: 1.5–11 % at the sweep points, 30 % offline.

  The prediction for P5 is that continuous batching moves the strict tier off "censored", because a request can
  start at the next decode step (~40–50 ms) instead of after the running batch (~1.7 s).

---

## 9. Measurement problems found, and disclosures
1. **The baseline's relaxed check run missed by −24.6 %** (§4.4).
   - Cause: a slower card (power-capped clock), amplified by queueing near the knee.
   - Reported under SPEC §7.5's "end-to-end check failed" outcome. (iii)'s blind spot to an overall slower card is
     shown with a direct sensitivity run (1.23 users).
2. **Three different T4s** (§2).
   - Every run records its card UUID, and every comparison above names the cards;
   - both Kaggle sessions were "T4 x2" machines (only `cuda:0` used, the other GPU idle).
3. **The batch driver lost a test line in batch A.** `xargs` stripped quotes, and `| tail` hid the failure. Fixed
   (`pipefail`); the smoke check passed in batch B (note §6).
4. **The profiler inflates CPU-side time** (profiled TPOT 180–247 ms against ~51 ms). Profiled runs are evidence
   for *where GPU time goes per kernel* only. The unprofiled idle estimate (§5.4) is an inference, labelled so.
5. **Sweep points have 1 run except the bracket** (SPEC §7.1 probe rule). F2 marks them as hollow markers.
   The **bring-up runs** (`p4-o1-bringup`, 3 × 50 measured, below the ≥ 200 a GPU point needs) are a diagnostic
   for the simulator only. They appear in F2 as measured data but are never a configuration point or a capacity.
6. **The censored strict P95 is roughly a 3rd-worst-of-50 statistic.** Its runs spread 1.53–1.68 s (dynamic); all three
   exceed 1 s by > 50 %.

---

## 10. The next bottleneck (what P5 attacks)
In order of what limits users per GPU:
1. **Head-of-line blocking** (§5.1) caps both tiers.
   - Continuous batching (vLLM) admits new requests at every step and lets finished ones leave. Waiting for a
     running batch (~1.7 s) becomes waiting for one step (~50 ms).
   - Prediction: the strict tier becomes measurable for the first time.
2. **KV-cache copies** (§5.3) cap how far batching scales. Paged attention reads the cache in place.
3. **Launch overhead** (§5.4): ~5–8 ms of every ~40–50 ms step. CUDA graphs remove it.
4. **The weight read itself** (§5.2): ~28 ms per step is the floor of every decode step. INT4 cuts the bytes ~4×
   (H5).
5. **The shared few-shot prefix** is ~87 % of every prompt. Prefix caching (H4) skips most of each prefill, which
   is what a newly admitted request waits for.
