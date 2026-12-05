# P3 analysis: the baseline on one T4. Fast kernels, idle GPU, tiny capacity

**Configuration:** `hf_sequential` (one request at a time, HF `generate`, eager PyTorch, SDPA attention), LLM-S =
`meta-llama/Llama-3.2-3B-Instruct` FP16 @ `0cb88a4`, 1× Tesla T4 (Kaggle; the machine had 2 T4s, only `cuda:0`
used), code `9bc91b5`, Kaggle batch A, 2026-11-09; the validation run (b) and second-session roofs come from
Kaggle batch B (code `0e2c0cc`, a **different physical T4**, §6), 2026-11-09/10. Replay: code `d13c5ac` (spec v1.3).

**Where the numbers come from:** run IDs are given inline. Every derived number (ratios, per-token times, the
M/G/1 model) is recomputed from committed run directories by [`p3_evidence.py`](p3_evidence.py). Its output is
committed as [`P3-baseline-evidence.txt`](P3-baseline-evidence.txt). Predictions are marked **(prediction)**.

> **Status:** complete, pending independent verification. The capacity is reported under **spec v1.3**
> (CR-001 → ADR-010): trace replay with idle-start calibration, label **"trace-replay (calibrated), validated"**
> (§6). Calibration was added *after* the uncalibrated check of run (b) failed; §6 gives both results.
---

## 0. Results in five lines
1. **Capacity:** 0.0243 req/s = **0.24 users per T4**, "trace-replay (calibrated), validated"
   (`results/p3-baseline-replay/replay.json`, SPEC §7.5 v1.3). Across the three input choices it is
   0.0235–0.0251 req/s (±3.3 %). The baseline cannot serve even one user at the SLO.
2. **At that load the GPU is idle 93 % of the time.** The limit is queueing, not compute: one request occupies the
   server for 2.77 s on average, so any request that arrives during it waits longer than the 1 s TTFT budget.
3. **H1 confirmed, narrowly:** batch-1 TPOT 39.1 ms = **1.46×** (weights ÷ copy bandwidth = 26.9 ms). The
   weight-reading kernels alone run at **245 GB/s**, at the measured copy roof. Kernel-launch and host overhead
   make up the rest.
4. **Quality and output-length reference (AC4):** chrF++ 42.92, BLEU 18.20, n_out mean 69.0 / P50 64 / P95 115.8,
   cap-hit 0 % (full test set, 3 identical repeats).
5. **Surprises:** the T4 hits its 70 W power cap and drops its clocks under sustained matmul, so the realistic
   matmul roof is 24 TFLOP/s, not 42.6. A torch.profiler window leaves a +10 ms/token overhead *after it closes*.
   The `gpu` block of `summary.json` was diluted by the idle second GPU (fixed).

---

## 1. What ran

| Experiment | What it is | Runs (`results/<exp>/<run_id>`) |
|---|---|---|
| `p3-roofs` | copy / read bandwidth, FP16 matmul n ∈ {2048, 4096, 8192}, 3 repeats inside the run | `20261109T184640-9bc91b5` |
| `p3-baseline-svc` | service-time runs: 20 dev warm-up + 265 test requests, back to back (SPEC §7.5 step 1) | `20261109T184653-9bc91b5`, `…T190025…`, `…T191357…` |
| `p3-baseline-lowload` | real open-loop runs at λ = 0.05 req/s, 70 requests (50 measured), trace `text-r0.05-n70-s1` | `20261109T192728-9bc91b5`, `…T195417…`, `…T202106…` |
| `p3-baseline-profile` | open-loop 1 req/s (overloaded on purpose), torch.profiler window 3 s, starting 30 s after the first token | `20261109T204759-9bc91b5`, `…T205122…`, `…T205448…` |
| `p3-baseline-replay` | trace replay of the service times (SPEC §7.5 steps 2–3) | `results/p3-baseline-replay/replay.json` |
| `p3-baseline-validation` | one real run at the replay capacity, 0.025 req/s, 120 requests (validation b), **batch B: a different T4** | `20261109T212127-0e2c0cc` |
| `p3-roofs` (2nd session) | the same roofs on batch B's T4 | `20261109T212113-0e2c0cc` |

All runs: telemetry at 10 Hz (NVML), send-lag P99 ≤ 1.3 ms (threshold 10 ms), 100 % success.

---

## 2. The roofs: what this T4 can actually do

`p3-roofs/20261109T184640-9bc91b5`, same Kaggle session as every baseline run:

| Roof | Measured | Nominal (datasheet) | Ratio |
|---|---|---|---|
| Copy bandwidth (`dst.copy_(src)`, 1 GiB, counts read + write) | **239.2 GB/s** | 320 GB/s | 0.75 |
| Read bandwidth (`src.sum()`, 1 GiB) | 269.7 GB/s | 320 GB/s | 0.84 |
| FP16 matmul, n = 2048 ("burst") | **42.6 TFLOP/s** | 65 TFLOP/s | 0.65 |
| FP16 matmul, n = 4096 / 8192 ("sustained") | 23.9 / **24.2 TFLOP/s** | 65 TFLOP/s | 0.37 |

**Why does matmul fall by almost half from n = 2048 to n ≥ 4096?** Telemetry from the same run explains it. While
the GPU sat at 100 % utilisation in the matmul phase, the SM clock was **675 MHz (p50)** at **69 W**, against a
70 W board limit. The clock briefly reached 1560 MHz first. The T4's 65 TFLOP/s assumes ~1590 MHz, and tensor
throughput scales with clock: 65 × 675/1590 ≈ 28 TFLOP/s, close to the 24 measured. The n = 2048 benchmark
(20 × 0.4 ms) finishes before the power controller reacts; the long ones don't. **A T4 is power-limited, not
compute-limited, in any sustained FP16 matmul.** For later phases (batched prefill, P4/P5) the honest compute roof
is ~24 TFLOP/s. The 42.6 value is the "best size" that `roofs.json` reports by rule (`fp16_rule`).

The **ridge point** (FLOP per byte where compute and bandwidth limits meet) is 42.6e12 / 239.2e9 ≈ **178
FLOP/byte** for the burst roof, and only **101** for the sustained one.

---

## 3. Predictions (made from the roofs, before looking at latency)

### 3.1 Decode: one token = one pass over all the weights (H1)
At batch 1, each decode step multiplies one activation vector by every weight matrix: a matrix-*vector* product
(GEMV). Every FP16 weight (2 bytes) is read once and used for 2 FLOPs (multiply + add), so the arithmetic
intensity is ≈ **1 FLOP/byte**, more than 100× below the ridge. The step is therefore memory-bound, and its
minimum time is the time to stream the weights from DRAM:

  weight bytes = 3 212 749 824 params × 2 B = **6.425 GB** (backend `/stats`, `p3-baseline-svc/20261109T184653-9bc91b5`)
  **TPOT ≥ 6.425 GB ÷ 239.2 GB/s = 26.9 ms** (copy roof), or 23.8 ms with the read roof **(prediction)**.

The KV cache is not worth adding at this size. 28 layers × 2 (K, V) × 8 KV heads × 128 dims × 2 B = 114 KB per
token, so a ~300-token context is ~34 MB, about 0.5 % of the weights.

### 3.2 Prefill: compute-bound
The prompt averages 234.9 tokens (`results/workload/fleurs_en_hi_test.stats.json`, Llama tokenizer).
2 × params × tokens = **1.51 TFLOP**, against 6.4 GB of weights: an intensity of **235 FLOP/byte**, above both
ridges. So prefill is compute-bound: **35 ms** at the burst roof, **62 ms** at the sustained roof, plus request
handling **(prediction)**.

### 3.3 Service time and capacity
- Service time S ≈ TTFT + n_out × TPOT. With the reference Hindi length (mean 67 tokens) at the roof, that is
  ≈ 0.06 + 67 × 0.0269 ≈ **1.9 s at the roofline** **(prediction)**.
- A one-at-a-time server is a single-server queue. Requests arrive at random (Poisson), and the order of arrivals
  does not change the work the server does. This is the classic **M/G/1** queue.
- Two facts about M/G/1 do most of the work:
  - **(i) P(a request has to wait) = ρ = λ·E[S]**, the server's busy fraction. A random arrival sees the server
    busy exactly as often as it is busy (the "PASTA" property).
  - **(ii) A request that has to wait typically waits for the rest of the job in front of it.** Long jobs cover
    more of the timeline, so an arrival is more likely to land inside one. The mean remaining time is therefore
    E[S²]/(2E[S]), which is *longer* than E[S]/2.
- The SLO needs P95 TTFT ≤ 1 s, so at most 5 % of requests may wait more than ~0.9 s. Most of the waiting ones
  will (fact ii). So **ρ can only be a few percent**. That gives capacity ≈ 0.05 / (P(remaining work > 0.9 s) ×
  E[S]).
- The guide's estimate in SPEC §7.5 was **0.02–0.04 req/s**. §5.1 makes this exact with the measured S.

---

## 4. Measurements

### 4.1 Service time (`p3-baseline-svc`, 3 repeats, 265 measured requests each)

| Metric | Run 184653 | Run 190025 | Run 191357 |
|---|---|---|---|
| TTFT P50 / P95 (s) | 0.1089 / 0.1144 | 0.1087 / 0.1140 | 0.1091 / 0.1146 |
| TPOT P50 / P95 (ms) | 39.08 / 40.14 | 39.20 / 40.21 | 38.92 / 39.76 |
| E2E P50 (s) | 2.590 | 2.599 | 2.559 |
| max requests in system | 1 | 1 | 1 |

- Memory on device 0: **6877 MiB** peak (NVML) − **448 MiB** idle baseline of the same GPU in this session
  (first samples of `p3-roofs/20261109T184640-9bc91b5/gpu.csv`) = 6429 MiB for the server process. Of that,
  torch had reserved 6252–6296 MiB (start–end of the run) and allocated 6136 MiB (weights 5.98 GiB); ~180 MiB is the CUDA context. 8.5 GB of
  the 15 GB T4 is free: room for a large KV cache for batching.
- Per-sample S over the 265 test samples: mean **2.767 s**, P50 2.575, P95 4.586, max 6.766 s. F (TTFT) has mean
  0.110 s (`replay.json → inputs`).
- The three repeats produced identical output text for every sample (greedy decoding is deterministic here). So
  the run-to-run spread is pure timing noise: under 1 % on TPOT and E2E.

### 4.2 Prediction vs measurement

| Quantity | Predicted | Measured | Ratio |
|---|---|---|---|
| TPOT (batch 1) | ≥ 26.9 ms (copy roof) | 39.08 ms | **1.46×** |
| Prefill TTFT | 35–62 ms + overhead | 108.9 ms (P50) | 1.8–3.1× |
| Mean service time | ≈ 1.9 s at the roofline | 2.767 s | 1.46× |

### 4.3 Low load (`p3-baseline-lowload`, λ = 0.05 req/s = 0.5 users)
P95 TTFT **1.239 / 1.211 / 1.273 s**: **SLO FAIL** in all three repeats. P50 TTFT is 0.144 s and P95 TPOT 41 ms.
At 0.5 users the baseline already misses the SLO. Of the 50 measured requests, 44–45 found the server idle and
5–6 arrived while it was busy. Those 5–6 are the slow tail.

---

## 5. Explanation: the bottlenecks, with evidence

### 5.1 Bottleneck 1 (the capacity limit): queueing behind a 2.8 s job
**The replay** (`replay.json`): the capacity search on the 265-request trace (seed 1) finds **0.0251 req/s =
0.25 users** with the plain back-to-back service times (`capacity_uncalibrated`, bracket ±2 %), and **0.0243 req/s
= 0.24 users** with the idle-start calibration of §6 (`capacity`, the reported value). At 0.0251 req/s,
ρ = 0.0251 × 2.767 = **0.069**: the GPU serves requests 6.9 % of the time and is idle for the other 93 %.

**The M/G/1 model** (prediction; Pollaczek–Khinchine form, fed with the 265 measured S values; `p3_evidence.py`):
- mean remaining work of the job in front, E[S²]/(2E[S]) = **1.56 s**, which is longer than the 1 s budget;
- P(remaining work > 0.89 s) = **0.68**, so about two thirds of the requests that wait at all break the SLO;
- capacity of an infinitely long Poisson stream: **0.0258 req/s (ρ = 0.071)**, within **3 %** of the
  uncalibrated replay (same inputs: the back-to-back S).

Two independent methods agree. Read in words: **the P95 TTFT SLO allows ~5 % of requests to wait, a waiting
request almost always waits too long, so the server may be busy only ~7 % of the time.** No kernel optimisation
moves this much. Halving S would roughly double capacity, to ~0.5 users. To serve many users, a request must not
wait for another request to *finish*: it must join the batch already running (P4, P5).

**This capacity is fragile.** Over 20 trace seeds at the (calibrated) capacity rate, P95 TTFT ranges from 0.180 s
(p10) to 1.286 s (p90), and only 70 % of seeds meet the SLO (`replay.json → capacity.spread`). With ~7 % of 265 requests
waiting, the P95 is decided by a handful of collisions, so different random traces give very different answers.
The low-load runs show the same thing: the M/G/1 model predicts P95 TTFT ≈ 2.1 s at 0.05 req/s for an infinitely
long stream, but the real 70-request trace scores 1.24 s because it happens to contain only 5–6 collisions.

### 5.2 Bottleneck 2 (per-request speed): decode streams the weights, near the roof
The profiler window (`p3-baseline-profile`, all three repeats agree to < 1 %; HTA kernel breakdown plus our own
`hta/kernel_busy.json`):
- 197 FP16 GEMV launches per token: 7 projections × 28 layers + the LM head, exactly the model's weight matrices.
- They take **26.2 ms per token**, which is **80 %** of all kernel time.
- 6.425 GB ÷ 26.2 ms = **245 GB/s**: 1.02× the copy roof and 0.91× the read roof.

**The weight-reading kernels already run at the memory roof.** Inside the kernels there is nothing left to gain at
batch 1. The only way to get more tokens out of each byte read is to **reuse each weight for several sequences**
(batching, H2) or to **read fewer bytes** (INT4, P5).

### 5.3 Bottleneck 3: launch and host overhead (~16 % of each token)
- Per token: **1621 kernels**, median kernel 2.8 µs. Total kernel time is **32.8 ms**: 26.2 ms of GEMV plus 6.6 ms
  of small kernels. Their names point to RMSNorm reductions in FP32, KV-cache concatenation (`torch.cat`, 2 per layer per token), dtype casts and element-wise multiplies; two small FP32 GEMVs per layer are not identified. Eager PyTorch
  launches every one of them from Python.
- TPOT without the profiler is 39.1 ms, so ≈ **6.3 ms per token (16 %)** the GPU waits for the host.
- NVML confirms it: during the service-time runs, device 0 shows **90 % utilisation** (p50,
  `p3-baseline-svc/20261109T184653-9bc91b5`). NVML counts the share of time any kernel is running.
- With the profiler on, the CPU cost per launch grows (8.3 µs CPU per `cudaLaunchKernel`). The window then shows
  77 ms per token, kernel-busy only 0.43, and HTA's idle breakdown: **98 % "host_wait"** (the GPU waited for the
  CPU), 2 % "kernel_wait". So the trace exaggerates the host share, but it shows the mechanism: idle comes from
  many tiny gaps (median 22 µs) between thousands of short kernels.
- The kernel *durations* in the trace match unprofiled decode: 32.8 ms of kernels is less than the 39.1 ms TPOT.
- The usual fixes are CUDA graphs and fused kernels. vLLM uses both (P5).

**Power and clocks during decode:** device 0 drew **67 W of 70 W** at an SM clock of **1125 MHz** (p50), even
though decode is memory-bound. Because the memory clock is separate, this does not slow the GEMVs (they reach the
roof, §5.2). It does slow the compute-heavy parts: the small kernels and the prefill.

### 5.4 Bottleneck 4 (small, but it shows up in validation): the idle GPU clocks down
- In the low-load runs the GPU is idle 87 % of the time, and its SM clock sits at **585 MHz** (p50 over the run).
- A request that arrives at an idle GPU gets its first token **+35 ms later** than the same sample in the
  back-to-back runs (median over 44–45 requests per repeat).
- Its decode also takes **+1 to +3 %** longer (median per repeat; `P3-baseline-evidence.txt`).
- The clock has to ramp up again for every isolated request. This is correlated evidence, not a controlled
  experiment.
- At these loads it is a few percent. It matters for §6: the replay uses service times measured on a GPU that
  never idled.

---

## 6. Replay vs real runs (SPEC §7.5 step 3)

Figure: [`F2_latency_kaggle_meta-llama-llama-3-2-3b-instruct.png`](../../report/figures/F2_latency_kaggle_meta-llama-llama-3-2-3b-instruct.png).
Solid = the real open-loop runs, one series per physical card: (a) on card GPU-32471e19 (batch A), (b) on card
GPU-5e2fea6d (batch B). Dashed diamonds = replayed P95 at each λ the capacity search tried (one seeded
265-request trace per λ, so not the same traces as the real runs). Dotted = the calibrated capacity.

### 6.1 What happened, in order (disclosure, SPEC §7.5 v1.3)
All times are UTC (`P3-baseline-evidence.txt`, section "Timeline"; commit times from git, IST = UTC + 5:30).
1. **Batch A:** service-time runs, the (a) low-load runs, and the plain (v1.2) replay. (a) passed at −6.8 %.
2. **21:21:27:** batch B's (b) run `20261109T212127-0e2c0cc` started, with its 20 unmeasured warm-up requests first.
3. **21:29:17** (02:59 IST): the draft note, commit `020aab6`, explained (a)'s under-prediction by the idle GPU's
   clock-down (§5.4). The (b) run had then been going for 8 minutes, but none of its data was visible to us: the
   run streams into Kaggle's `/kaggle/working`, which we only see after download.
4. **After 21:34:** the first *measured* (b) request was sent, 788.8 s after the first request. This is a lower
   bound: the server load time before the first request is not included.
5. **22:46:15:** the (b) run ended.
6. **23:25:45** (04:55 IST): batch B merged, commit `9aa6177`. The plain replay failed (b): predicted 0.617 s
   against 0.887 s measured (−30.5 %, tolerance ±0.2 s).
7. **CR-001** proposed calibrating for the idle-start effect. The guide accepted a modified version as spec v1.3
   (ADR-010): a state-dependent calibration with factors from (a) only, and a three-part validation.
8. **`llmserve replay` was re-run** under v1.3. No GPU time was used and no run was repeated.

So the calibration was added *after* the uncalibrated (b) check failed. The mechanism it corrects was written down
from (a) 8 minutes after the (b) run started, but before its first measured request and before any (b) data could
be seen. Its factors come from (a) only.

### 6.2 Step 2a: the idle-start calibration
- Back-to-back runs keep the GPU busy. In an open-loop run at low load, most requests arrive at an idle GPU whose
  clocks have dropped (§5.4).
- A request that queues starts right after another one finishes, with warm clocks: the back-to-back condition.
- So the replay is **state-dependent**:
  - a request that starts on an idle server uses S × k_S and F + d_F;
  - a request that starts at the previous finish keeps S and F.

| (a) run (card A) | idle starts / queued (measured) | k_S = median S_real/S | d_F = median F_real − F |
|---|---|---|---|
| `20261109T192728-9bc91b5` | 44 / 6 | 1.0311 | +35.0 ms |
| `20261109T195417-9bc91b5` | 45 / 5 | 1.0206 | +35.2 ms |
| `20261109T202106-9bc91b5` | 44 / 6 | 1.0398 | +34.9 ms |
| **median (used)** | | **1.0311** | **+35.0 ms** |

For comparison, the (b) run's own idle-start factors (card B) are k_S 1.0560, d_F +36.2 ms. They are used only for
the (iii) sensitivity capacity, never for calibration. On the M1 fake backend, which has no clocks to ramp, the same
procedure gives k_S 1.0071, d_F +2.2 ms (`results/p3-fake-replay/replay.json`), as P3-AC3(c) expects.

### 6.3 The three-part validation (`replay.json → validation`)
**(i) Structure check (MUST): PASS on all 4 real runs.**
- **Test:** replay each run's trace arrivals with its own S_real, F_real.
- **Result:** the replayed P95 TTFT matches the measured one within 0.001 s; the tolerance is 0.05–0.064 s.
- In every run, the replay queues exactly the same requests as reality.
- This confirms the one-server FIFO structure (no overlap, no dead time). It is close to an identity by
  construction.

It also tests the state-dependent assumption directly. The table shows the per-request error of the step-1 inputs
against S_real, as the median of (pred − real)/real:

| Run | Card | Idle starts: uncalibrated → calibrated | Queued (always uncalibrated) |
|---|---|---|---|
| (a) `…192728…` | A | −3.0 % → +0.0 % (n=44) | −2.0 % (n=6) |
| (a) `…195417…` | A | −2.0 % → +1.0 % (n=45) | +0.1 % (n=5) |
| (a) `…202106…` | A | −3.8 % → −0.8 % (n=44) | −2.8 % (n=6) |
| (b) `…212127…` | **B** | −5.3 % → −2.4 % (n=94) | **−6.6 %** (n=6) |

- **On card A:** the calibration removes the idle-start bias, and queued requests are already within ~0–3 %.
- **On card B:** *everything* is slower, queued requests included. That is the slower card (§6.5), not the idle
  effect.

**(ii) End-to-end check: PASS, narrowly.**

| Point | Trace | Plain replay | **Calibrated replay** | Measured | Error (calibrated) | Tolerance | Verdict |
|---|---|---|---|---|---|---|---|
| (a), calibration source, median of 3 | `text-r0.05-n70-s1` | 1.155 s | 1.247 s | 1.239 s | +0.008 s (+0.6 %) | ±0.248 s | PASS (not independent) |
| **(b), independent**, 1 run | `text-r0.025-n120-s1` | 0.617 s (FAIL) | **0.722 s** | **0.887 s** | **−0.165 s (−18.6 %)** | ±0.200 s | **PASS** |

- **The margin is thin:** 0.035 s of the 0.2 s tolerance is left.
- **What is left of the error** is the card difference. Scaling every request by the (b) run's own drift
  (× 1.057, + 37 ms) predicts 0.846 s (`P3-baseline-evidence.txt`), and queued requests on card B ran 6.6 % slow.
- **(b) ran before v1.3 existed,** at 0.025 req/s: the plain replay's capacity rounded down. The calibrated capacity
  rounds down to 0.024. So `replay.json` warns that the run's trace differs from the one now planned. The run was
  at ~3 % *more* load than the calibrated capacity, the harder side. ADR-010 rules out a re-run.

**(iii) Capacity three ways: within 3.3 % (limit 10 %).**

| Inputs | Capacity (req/s) | Users |
|---|---|---|
| uncalibrated (back-to-back) | 0.02511 | 0.251 |
| **calibrated (step 2a), reported** | **0.02430** | **0.243** |
| (b)'s own factors (card B, real conditions at the knee) | 0.02353 | 0.235 |

**Outcome (SPEC §7.5):** (i) and (ii) pass → **0.0243 req/s = 0.24 users per T4, "trace-replay (calibrated),
validated"**. The (iii) range 0.0235–0.0251 is the honest uncertainty: the card matters about as much as the
calibration does.

### 6.4 Why the plain replay under-predicted (the v1.2 result, kept)
All numbers below are in `P3-baseline-evidence.txt`, sections "Validation (b)" and "Open-loop service time …".
- **The model is exact.** Replay the (b) run with *its own* service times. For each request, take the time from
  when the server could start it (max(arrival, previous finish)) to its last token. The replay then gives P95 TTFT
  **0.888 s** against **0.887 s** measured (0.887 s with the trace offsets `replay.json` uses), and the same 6 of
  100 measured requests queue in both.
- **Bias 1, on any card: the GPU runs slower after being idle.** Medians over measured requests, against the
  back-to-back per-sample medians:

  | Run | Card | Service time | First token | Decode part |
  |---|---|---|---|---|
  | (a) `…192728…` | A | ×1.031 | +35 ms | ×1.025 |
  | (a) `…195417…` | A | ×1.020 | +36 ms | ×1.011 |
  | (a) `…202106…` | A | ×1.039 | +35 ms | ×1.030 |
  | (b) `…212127…` | B | ×1.057 | +37 ms | ×1.044 |

  This is also why (a) under-predicted by 6.8 %. A request that waits behind an idle-start request inherits that
  request's extra ≈ 0.035 + 0.02 × 2.8 ≈ 0.09 s, which matches (a)'s 0.084 s gap. On the M1 fake backend, the
  opposite bias (request-in overhead counted in S, `docs/notes/P3-gpu-baseline.md` §3) was ~5.7 ms, 0.2 % of S
  here and negligible.
- **Bias 2, batch B only: a slower card** (§6.5).
- **Why a few percent on the inputs becomes 30 % on P95.**
  - At ρ ≈ 7 % only 6 of the 100 measured requests wait.
  - P95 of 100 values lies between the 95th and 96th smallest. So it lands on the *smallest* of the waiting
    requests' TTFTs: request #72, replay 0.598 s vs real 0.870 s.
  - A waiting request's wait is the leftover service of the request in front, and every one of those requests ran
    0.15–0.24 s longer, so the whole shift lands on P95.
  - **A tail percentile of a lightly loaded queue amplifies small service-time errors. The capacity does not:**
    that is why (iii) is the robust number.
- CR-001 first proposed *uniform* scaling (every request × 1.031, + 35 ms): (b) 0.757 s, capacity 0.0240
  (`P3-baseline-evidence.txt`, marked superseded). The guide chose the state-dependent version, which is more
  faithful to the mechanism. It predicts (b) a little lower (0.722 s), because queued requests keep their warm
  service times.

### 6.5 Two T4s, two speeds
- **Different physical cards:** batch A device 0 was GPU-32471e19 and batch B device 0 was GPU-5e2fea6d
  (`results/kaggle-logs/p3a-env.txt`, `p3b-env.txt`).
- **Clock:** at the same ~65 W board power, card B held a median busy SM clock of **735 MHz**, against
  **1125–1170 MHz** on card A.
- **Roofs:**
  - sustained 8192³ matmul: 21.6 vs 24.2 TFLOP/s (−10 %), at a matmul-phase clock of 600 vs 675 MHz
    (`p3-roofs/20261109T212113-0e2c0cc` vs `…184640-9bc91b5`);
  - burst copy/read bandwidth: within 2 %.
- **Why:** both are the same model with the same 70 W cap, but one chip needs more power per MHz (leakage,
  temperature). A power-capped GPU turns that variation directly into clock speed. Decode is memory-bound and lost
  only ~2 % more than on card A; compute-bound phases lose more.
- **What changed because of this:**
  - every run now records the GPU UUIDs (`meta.json → hardware.gpu_uuids`, `backend_gpu`; SPEC §7.2 v1.3);
  - telemetry records temperature and throttle reasons (§8.3 SHOULD), so the next slow card can be explained,
    not just noticed;
  - from P4 on, comparisons across sessions name the cards and both sessions' roofs.

---

## 7. Hypothesis verdict

**H1: CONFIRMED (narrow margin).**
- Measured batch-1 TPOT 39.08 ms (median of the three runs' P50s) = **1.455×** weights ÷ measured copy
  bandwidth (26.9 ms). That is within the 1.5× limit.
- Against the read roof (23.8 ms) the ratio is 1.64×, so the verdict depends on which bandwidth counts. SPEC §8.4
  names the large copy, and that is the roof used.
- The stronger evidence: the GEMV kernels themselves stream the weights at 245 GB/s, right at the roof. The gap to
  1.5× is launch/host overhead (16 %) and small kernels (17 %), not slow memory access.

**Output-length reference (SPEC §5.4) for every later comparison**, full test manifest,
`p3-baseline-svc/20261109T184653-9bc91b5` (identical in all three repeats):

| n_out mean | n_out P50 | n_out P95 | cap-hit rate (rule `finish_reason`, max 256) | chrF++ | BLEU |
|---|---|---|---|---|---|
| **69.01** | 64 | 115.8 | **0.0 %** | **42.92** | **18.20** |

- The reference Hindi under the same tokenizer has mean 67.0, P50 63, P95 109.4. The model writes 3 % more tokens
  than the human translation, and no output hit the 256-token cap.
- So later configurations are compared against: **cap-hit 0 %, mean n_out 69.0** (thresholds: +2 points, ±10 %).

---

## 8. Measurement problems found (and what was done)
1. **The profiler leaves overhead behind.** In all three profiled runs, the 9 requests that finished before the
   window had a median inter-token gap of **39.2–39.4 ms**. The 30 requests that started after the window closed
   had **49.0–50.0 ms**, and NVML utilisation fell from ~90 % to ~68 %.
   - Kernel time per token stayed the same; the extra ~10 ms per token is host-side.
   - Our `TimedProfiler.tick()` returns immediately after the window, so the residue is inside torch/Kineto after
     `stop()`. The cause is **not identified**.
   - Consequences:
     - profiled runs are never latency points (already labelled in their `meta.json` notes);
     - their TPOT P50 of ~50 ms must not be compared with anything;
     - in P4+, profile in separate runs, as here. Testing Kineto's CUPTI teardown is carried forward.
2. **`summary.json → gpu` averaged both T4s.** The machine had 2 GPUs and only `cuda:0` worked, so every mean was
   halved. Example: `p3-baseline-svc/20261109T184653-9bc91b5` reports a utilisation mean of 45 % and an SM clock
   of 705 MHz; device 0 alone is 90 % and 1125 MHz.
   - Fixed: `telemetry.gpu.summarize_csv(devices=…)` now aggregates only the backend's device (test
     `test_summary_restricted_to_the_serving_device`).
   - Batch A summaries are left as they are (result files are never edited). This note uses per-device values
     recomputed from `gpu.csv`.
3. **The vLLM probe failed** (`results/kaggle-logs/vllm-probe.txt`): an unpinned install pulled transformers 5.x,
   which is incompatible with vLLM 0.7.3. Pinned to 4.49.0 and retried in batch B
   (`results/kaggle-logs/vllm-probe-p3b.txt`). That got past the tokenizer but failed on
   `ModuleNotFoundError: setuptools` (triton 3.1.0 imports it, and a uv venv has none). `setuptools` is now added
   to the probe; not yet re-run. Also, `generation_config="vllm"` is read by vLLM 0.7.3 as a repo name (404s in the
   log), so it is dropped from the probe (P5 carry-forward updated).
4. **Kaggle cards differ from session to session** (§6.5). Same-session roofs (SPEC §8.4) catch this for the
   roofline. The v1.2 trace-replay protocol did not; spec v1.3 now records GPU UUIDs and throttle telemetry. Both batches also got a 2×T4
   machine although "GPU T4 x1" was selected. The (b) run was made from bundle `0e2c0cc`, before the telemetry
   fix, so its `summary.json` gpu block still averages both cards (not edited; §6 uses device 0 only).

---

## 9. The next bottleneck (what P4 attacks)
- The baseline's capacity is set by **making requests wait for whole requests**, and its speed by **reading
  6.4 GB of weights for every single token of every single request**.
- Batching attacks both. One decode step reads the weights once for B sequences, and a new request can join after
  at most one step instead of waiting a whole 2.8 s job.
- **(prediction, to be tested as H2 in P4)** In the memory-bound regime a step costs ≈ weight bytes ÷ bandwidth,
  plus KV-cache reads that grow with B. At B = 32 with ~300-token contexts, the KV cache is 32 × 34 MB ≈ 1.1 GB,
  about 17 % of the weight bytes. So step time should rise only ~20–30 % from B = 1 to B = 32 while tokens per
  step rise 32×. Expect a 10–25× gain in tokens/s, minus the padding and early-finish waste that static batching
  adds (P4-AC4).
- The 16 % host overhead per step does not shrink with B, but it is shared by B tokens.
