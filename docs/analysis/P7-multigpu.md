# P7 analysis: two T4s. Tensor parallelism wins because communication is cheap and INT4 is not

**Configuration:**
- **Hardware:** Kaggle "T4 x2" notebooks. Two Tesla T4s (sm75, 16 GB, FP16 only) behind the CPU's PCIe host bridge
  (topology `PHB`), 31 GB host RAM, no swap. Five sessions, each with its own card pair (§7.1).
- **Engine:** vLLM 0.7.3 (V0 engine), CUDA graphs, prefix caching, chunked prefill 512, `max_model_len` 2048,
  `gpu_memory_utilization` 0.90 unless stated. HF `hf_sequential` and our dynamic batcher for the baseline and O1.
- **Models (SPEC §4.4):** LLM-S `meta-llama/Llama-3.2-3B-Instruct`, LLM-L `meta-llama/Llama-3.1-8B-Instruct` (FP16,
  16.06 GB, so it does not fit on one T4) and its AWQ INT4 checkpoint. ASR `openai/whisper-large-v3-turbo` for AC5.
- **Workload:** the saved FLEURS en→hi traces, the same prompt builder and greedy decoding as every phase. Text SLO:
  P95 TTFT ≤ 1 s, P95 TPOT ≤ 100 ms (strict); speech SLO: P95 TTFT_speech ≤ 1.5 s. One user = one request per 10 s.

**Where the numbers come from:**
- [`p7_multigpu.py`](p7_multigpu.py) → [`P7-multigpu-evidence.txt`](P7-multigpu-evidence.txt) ("evidence §N"). It
  reads only `results/`, plus the gitignored p7e traces for evidence §6b.
- The balancer hop on the M1: [`P7-lb-hop-evidence.txt`](P7-lb-hop-evidence.txt).
- Predictions, committed before each batch: [`docs/notes/P7-multigpu.md`](../notes/P7-multigpu.md) §2 (p7a), §3 (p7b),
  §4 (p7c), §8 (p7d split re-check), §9.4 (p7e). **(prediction)** marks one. **(arithmetic)** marks a number computed
  *after* the measurement from measured inputs, to check a mechanism.
- "Busy clock" = median over a capacity point's runs of the telemetry's mean SM clock over the measured window.
  "Sustained clock" = SPEC §8.4 card test (60 s of n = 8192 FP16 matmuls) at the start and end of every session.
- Figures: `report/figures/F5_waterfall.png` (the one-card F5), `F7_multigpu.png`, and the secondary
  `F5_waterfall_p6a.png` (cross-card, labelled).

---

## 0. Results in eight lines

1. **One-card waterfall (AC0, card `GPU-3de20c73`, sustained 585 → 525 MHz):** baseline 0.238 → O1 7.0 (relaxed) →
   vLLM FP16 35.2 → + prefix caching 78.1 → + INT4 44.3 → + chunked prefill **113.8 users**. Headline strict ratio
   **478×** (evidence §2).
2. **LLM-L on two GPUs (AC2):** FP16 tensor parallel (TP=2) **90 users**; INT4-AWQ, two replicas **32 users**; one
   INT4 replica 16 users (evidence §3).
3. **H6 is refuted:** TP=2 holds **2.8×** the users of two INT4 replicas.
4. **Why:** at the capacity point each extra concurrent stream adds **0.68 ms** to TPOT under TP=2 but **3.2–3.6 ms**
   under INT4-AWQ on the T4. So ~46 streams fit under the TPOT SLO with TP=2 and ~7.6 per GPU with INT4
   (evidence §3b).
5. **Communication is cheap (AC3, rank 0, 1 req/s):** **4.0–4.7 %** of a decode step. vLLM uses its own one-stage P2P
   all-reduce (65 per forward); an 8 KiB all-reduce takes 10–12 µs, against 89 µs for NCCL in our microbenchmark
   (evidence §4, §6).
6. **Scaling efficiency (AC4):** INT4 two replicas ÷ (2 × one) = **1.00**; LLM-S best ≥ **0.89** (search open)
   (evidence §3).
7. **Speech placement (AC5):** ASR on its own GPU **20 users** (p7d), co-located time-sliced **2.7**, co-located under
   CUDA MPS **5.5** (p7c) (evidence §8). Within one session (p7c) the split placement measured ≥ 10 users by protocol,
   so split ÷ co-located is ≥ 3.7× in-session and 7.4× across the two sessions.
8. **Cost:** 25.4 GPU-h of batch steps against an 18 h budget (evidence §1); 5.6 h of it was batch p7e, where two
   simultaneous trace exports most likely exhausted host RAM (§4.5).

---

## 1. P7-AC0: the one-card waterfall (F5)

### 1.1 Prediction (notes §2.2, before p7a)

The vLLM capacities scale with the busy clock `f` of the card at its capacity point: FP16 0.057 f, best configuration
0.168 f users per MHz (observed on two earlier cards). The baseline is weight-read bound, so it should not scale with
the clock. Hence the headline ratio "≈ 0.168 f ÷ 0.24": ≈ 350× at 500 MHz, ≈ 700× at 1000 MHz.

### 1.2 Measurement (session p7a, card `GPU-3de20c73`, device 0; evidence §2)

| Step | Strict users | Relaxed users | Output tokens/s | Busy clock | Gain over previous step |
|---|---|---|---|---|---|
| Baseline `hf_sequential` (trace replay) | 0.238 | 1.345 [1.22, 1.36] | 9.3 (derived) | 953 MHz | |
| O1 dynamic(16) | < 0.5 (censored, cited from P4) | 7.0 [7.0, 7.875) | 47.7 | 1021 MHz | relaxed 5.2–5.7× |
| O2 vLLM FP16 | 35.2 | 35.2 | 233 | 567 MHz | relaxed 5.0× |
| + prefix caching | 78.1 | 78.1 | 480 | 636 MHz | 2.22× |
| + INT4-AWQ | 44.3 | 44.3 | 286 | 658 MHz | 0.57× |
| + chunked prefill (ablation on + prefix) | **113.8** | 113.8 | 734 | 659 MHz | 1.46× (over + prefix) |

- Baseline service time: TPOT P50 39.2–39.3 ms, E2E mean 2.792–2.802 s, n_out 69.0, chrF++ 42.92 (3 runs; chrF++ throughout is over the 265 measured requests): P3's
  reference, reproduced on another card.
- **Headline, one card:** 113.8 ÷ 0.2378 = **478×** (prediction at f = 659 MHz: 0.168 × 659 ÷ 0.24 ≈ 461×).

**Earlier sessions alongside** (cross-card; strict users and busy clock; these sessions predate the sustained test,
evidence §2b):

| Step | P5 session 2 (`GPU-6326f303`) | p6a re-check (`GPU-f7cdccaf`) | p7a (`GPU-3de20c73`) |
|---|---|---|---|
| O2 vLLM FP16 | 50.0 at 861 MHz | 28.1 at 496 MHz | 35.2 at 567 MHz |
| + prefix caching | 100.0 at 1002 MHz | 56.3 at 482 MHz | 78.1 at 636 MHz |
| + INT4-AWQ | 70.0 at 895 MHz | 35.0 at 563 MHz | 44.3 at 658 MHz |
| + chunked prefill (best) | 180.0 at 925 MHz | 90.0 at 535 MHz | 113.8 at 659 MHz |

p6b's best configuration at gmu 0.70: 113.8 users at 678 MHz (`GPU-ad3468ad`). The same configuration varies 2×
across cards, tracking the busy clock: that is why SPEC v1.7 asks for a one-card waterfall.

### 1.3 Explanation

- **Why the clock matters for vLLM and not for the baseline.** The baseline decodes one request at a time. At batch 1,
  every token reads all 6.4 GB of weights, so it is bound by memory bandwidth (P3), and the T4's memory clock does
  not move with the power cap. vLLM's capacity is set by how many concurrent streams fit before P95 TPOT reaches
  100 ms. Each extra stream adds compute (GEMM rows, attention), and compute *does* scale with the SM clock.
  Measured: FP16 35.2 ÷ 567 = 0.062 users per MHz (prediction 0.057 ± 15 % ✓); best 113.8 ÷ 659 = 0.173 (prediction
  0.168 ± 10 % ✓).
- **Why the T4 runs below its sustained clock under a matmul test but near it under serving.** The sustained test
  saturates the tensor cores and hits the 70 W cap at 525–585 MHz. Serving loads draw less power per cycle, so the
  power cap allows 567–659 MHz under vLLM and ~1000 MHz under the batch-1 baseline and O1, which hardly use the tensor
  cores.
- The mechanisms behind each step (padding and head-of-line blocking for O1 vs O2, prefix reuse, AWQ's dequantisation
  cost) were explained in P4 and P5. P7 re-measured them on one card so the ratios are not cross-card. All four vLLM
  configurations moved up from p6a's brackets, consistent with this card running faster than p6a's (busy 567–659 vs
  482–563 MHz).

---

## 2. P7-AC1: topology and the all-reduce microbenchmark

**Prediction (notes §3.2):** `PHB`/`NODE`/`SYS` topology, P2P **not** available, NCCL over SHM; 8 KiB in 15–40 µs;
64 MiB bus bandwidth 3–8 GB/s.

**Measurement (`p7d-allreduce/20261114T174226-697a6b7`, evidence §4):** topology `PHB`, P2P reported available in
both directions, NCCL 2.21.5 chose `SHM/direct/direct` with 2 channels; every result checked correct.

| Message | Time per all-reduce | Bus bandwidth |
|---|---|---|
| 8 KiB | 88.9 µs | 0.09 GB/s |
| 256 KiB | 128.0 µs | 2.05 GB/s |
| 2 MiB | 577.2 µs | 3.63 GB/s |
| 64 MiB | 16 792 µs | **4.00 GB/s** |

Verdicts: topology ✓; P2P ✗ (it is available); 8 KiB ✗ (2.2–5.9× slower); 64 MiB ✓.

**Explanation: the α–β model.** A message of n bytes takes about t(n) = α + n/β. From the table: below 64 KiB the
time stays at 85–90 µs whatever the size, so **α ≈ 85 µs** (**arithmetic**); above 8 MiB it grows linearly at
**β ≈ 4.0 GB/s**. The crossover n = α·β ≈ 340 KB is where the two terms are equal.
- β is low for PCIe Gen3 x16 (~12 GB/s per direction) because NCCL's SHM path copies through host memory: GPU → host
  → GPU, two crossings of the bus per byte.
- α is high because every NCCL call goes through its protocol machinery plus the SHM handshake through the CPU.
- A decode step's all-reduce is tiny: one token × 4096 hidden × 2 bytes = 8 KiB. So decode all-reduces sit fully in
  the α regime: **latency, not bandwidth, is what matters for TP decode.** That is why vLLM's own kernel (§4.2) wins.

---

## 3. P7-AC2 and AC4: capacities, memory and scaling efficiency (F7)

### 3.1 Measurement (session p7b, cards `GPU-9ece4097` (device 0) + `GPU-f00129c2`; evidence §3)

| Configuration | GPUs | Capacity (strict = relaxed) | Batch-1 TPOT P50 | Weights / KV per GPU (vLLM log) | chrF++ |
|---|---|---|---|---|---|
| (a) LLM-L FP16, TP=2 | 2 | **90 users** [9.0, 10.0) req/s | 51.2–51.5 ms | 7.51 / 5.43 GiB, 4 400 blocks | 47.52 |
| (b) LLM-L INT4-AWQ, one replica | 1 | **16 users** [1.6, 1.8) | 46.7–47.1 ms | 5.37 / 6.51 GiB, 3 333 blocks | 45.97 |
| (c) LLM-L INT4-AWQ, two replicas + our balancer | 2 | **32 users** [3.2, 3.6) | (= b) | (= b) | (= b) |
| LLM-S best, one replica | 1 | 112.5 users [11.25, 12.5) | | | |
| LLM-S best, two replicas | 2 | **≥ 200 users** (search open) | | | |

- **Scaling efficiency (AC4)** = capacity(2 GPUs) ÷ (2 × capacity(1 GPU)), same session, same machine:
  - INT4 replicas: 32 ÷ (2 × 16) = **1.00** (prediction 0.85–1.0 ✓);
  - LLM-S best: ≥ 200 ÷ 225 = **≥ 0.89**. The 20 req/s probe passed with a valid send lag; the three 29 req/s probes
    had send-lag P99 12.9–15.4 ms (> 10 ms, invalid: the load generator's own limit) and failed the SLO, so the upper
    end of the bracket is unmeasured.
  - TP=2 has no one-GPU reference: FP16 8B does not fit on one T4.
- **Clocks (AC4), per GPU (evidence §3, §3b):**

  | | `GPU-9ece4097` (device 0) | `GPU-f00129c2` (device 1) |
  |---|---|---|
  | SPEC §8.4 sustained clock, start → end | 600 → 540 MHz | 615 → 600 MHz |
  | Busy at the (b) one-replica capacity point | 597–600 MHz | — |
  | Busy at the (c) two-replica capacity point | 592–625 MHz | 536–586 MHz |
  | Busy at the (a) TP=2 capacity point | 958–961 MHz | 848–857 MHz |

  Device 1 ran up to ~10 % slower than device 0 at the two-replica point, yet the efficiency is 1.00 (its bracket
  [32, 36) is coarser than the gap), so the clock gap did not measurably limit it. A TP=2 server runs at the slower
  card's pace: every all-reduce waits for both ranks.
- **Memory:** both fit far more KV than the load needs. TP=2 holds 4 400 blocks × 16 = 70 k tokens per GPU; at
  capacity ~46 streams × ~300 tokens ≈ 14 k tokens (**arithmetic**). Neither configuration is KV-bound.
- **The balancer hop** costs +2.3 ms P50 / +3.8 ms P95 TTFT and nothing on TPOT (M1 harness check,
  `P7-lb-hop-evidence.txt`). It is not what limits (c).

### 3.2 Explanation: streams per GPU at the TPOT limit (Little's law)

Every vLLM capacity in this project has been TPOT-bound (strict = relaxed). So the question is: **how many streams can
decode together before P95 TPOT reaches 100 ms?** Little's law gives the mean number of requests in the system at the
capacity point, L = λ × E2E mean (evidence §3b):

| Configuration at capacity | λ | E2E mean | L per GPU-set | TPOT P50 | Batch-1 TPOT | Added per stream |
|---|---|---|---|---|---|---|
| (a) TP=2 FP16 | 9.0 req/s | 5.48 s | **46.5** | 83.1 ms | 51.5 ms | **0.68 ms** |
| (b) INT4, one GPU | 1.6 req/s | 5.00 s | **7.6** | 71.1 ms | 46.7 ms | **3.19 ms** |
| (c) INT4, two replicas | 3.2 req/s | 5.17 s | 7.6 per replica | 74.2 ms | 46.7 ms | 3.64 ms |

(Slope = (TPOT P50 − batch-1 TPOT) ÷ L: a straight-line model, **arithmetic**.)

- **The intercepts are similar** (47–52 ms). At batch 1 both are weight-read bound: TP=2 reads 8.03 GB per GPU per
  step, INT4 reads 3.6 GB of packed weights but spends ~1.8× its roofline unpacking them (P5).
- **The slopes differ by ~4.7–5.4×.** An FP16 GEMM on the tensor cores adds one more row of a matrix–vector product almost
  for free while the weights stream from memory: the extra row costs FLOPs, and the T4 has FLOPs to spare at small
  batch. The AWQ GEMM on sm75 (vLLM has no Marlin kernel for Turing) dequantises in software for every tile it
  computes, so each extra row adds integer unpacking work on the CUDA cores (the mechanism P5 measured as a 2.2×
  steeper per-stream slope for LLM-S; not profiled again in P7). INT4 trades memory, which is not the limit here
  (§3.1), for compute, which is.
- **Part of the slope gap is the clock, not the kernel.** Under TP=2 the two GPUs ran at 958–961 and 848–857 MHz busy;
  the INT4 replica at 597–600 MHz on the same card (table in §3.1). Each TP=2 GPU computes half of every layer and
  then waits at the all-reduce, so it draws less power and the 70 W cap allows a higher clock. If the per-stream
  compute cost scaled fully with the clock, TP=2's slope at the INT4 replica's 600 MHz would be about
  0.68 × 857 ÷ 600 ≈ 0.97 ms per stream, set by the slower card (**arithmetic**, an upper estimate). That still
  leaves INT4-AWQ **≈ 3.3× steeper** per stream (3.19 ÷ 0.97). Of the measured 4.7× (3.19 ÷ 0.68), the clock accounts
  for a factor ≈ 1.4 and the AWQ kernel for the remaining ≈ 3.3×. The higher clock is itself a property of TP on power-capped cards, not an accident.
- **Prediction check (notes §3.2):** slopes 1.26 ms (a) and 5.7 ms (b), intercepts ~31 and ~26 ms. Both slopes were
  over-predicted and both intercepts under-predicted; the ranking, and therefore H6's verdict, was right.
- **Output-length guard (SPEC §5.4):** P3 reference cap-hit 0 %, mean n_out 69.0. At every P7 capacity point and
  service-time series (evidence §2c): cap-hit 0–0.64 %, mean n_out 64.7–70.6 (−6.2 % to +2.3 %), all inside the
  +2 points / ±10 % thresholds. LLM-L FP16 TP=2 and INT4 service time: cap-hit 0, n_out 66.3 (−3.9 %); the lowest is
  LLM-S + INT4 at 64.7 (−6.2 %). So every comparison in this note may use tokens/s as well as users.
- **Per GPU, the 8B model is dearer:** 90 users on 2 GPUs = 45 per GPU, against 112.5 for LLM-S on one GPU in the
  same session. It buys quality: chrF++ 47.52 (TP=2) against 42.92 for the LLM-S baseline (evidence §2, §3), at
  ~2.5× the GPU cost per user (**arithmetic**).

---

## 4. P7-AC3: the communication share, from profiler traces

### 4.1 What was measured, and what is missing

- **Data:** batch p7e, cards `GPU-3f4f1871` + `GPU-9e3f7810`. vLLM's profiler window brackets the whole load (24
  requests at 1 req/s, ~28 s). Of six TP=2 profiled runs, **two wrote a trace, for rank 0 only**
  (`p7e-l-fp16tp2-profile-r1/20261114T200215-8e7d14d` and `/20261114T205006-8e7d14d`). Rank 1 never wrote one, and
  no 4 req/s run did. §4.5 explains why. The student accepted AC3 from rank 0 on 2026-11-15.
- **Rule** (`trace_analysis.comm_share`): each forward is split at its first RMSNorm kernel; comm = the time of every
  NCCL or vLLM custom all-reduce kernel inside it (this includes waiting for rank 1); share = comm ÷ forward span.

### 4.2 Measurement (evidence §6, §6b)

| Forward kind (rank 0) | Forwards per run | Comm per forward | Forward span | **Comm share** (median) |
|---|---|---|---|---|
| decode | 505 / 507 | 1.97 / 1.61 ms | 40.6 / 40.1 ms | **4.7 % / 4.0 %** |
| mixed (decode + a prefill chunk) | 20 / 19 | 18.5 / 16.6 ms | 74.6 / 74.9 ms | 23.9 % / 21.1 % |
| prefill only | 4 / 4 | 18.1 / 24.5 ms | 69.8 / 89.8 ms | 20.6 % / 17.9 % |

**A decode step at batch 1, rank 0** (169 forwards per run):

| Part | Time | Share of the span |
|---|---|---|
| GEMMs | 29.4–29.6 ms | 80 % |
| Idle gaps between kernels | 4.1 ms | 11 % |
| Communication | 1.23–1.37 ms | **3.4–3.7 %** |
| Attention + other | 1.7–2.0 ms | 5 % |
| **Span** | **36.5–37.2 ms** | |

From batch 1 to batch 8 (CUDA-graph sizes) the span grows to 42.3–42.8 ms and comm to 2.3–2.4 ms (5.5–5.7 %).

**Which kernels** (decode, medians per forward): 65 × `vllm::cross_device_reduce_1stage` (1.48–1.78 ms),
9 × `ncclDevKernel_Broadcast` (62–68 µs) and 1 × `ncclDevKernel_SendRecv` (66–70 µs).

**The custom all-reduce against NCCL's**, by message size (tokens × 4096 × 2 bytes):

| Message | Custom kernel (p7e traces, median) | NCCL SHM (p7d benchmark) |
|---|---|---|
| 8 KiB (one decode token) | 10.3–12.2 µs | 88.9 µs |
| 32 KiB (four tokens) | 18.1–21.5 µs | 85.7 µs |
| 1.77 MiB (226-token prefill) | 518–521 µs ≈ 3.6 GB/s | 577 µs at 2 MiB ≈ 3.6 GB/s |

### 4.3 Explanation

- **Why 65 all-reduces.** Megatron-style tensor parallelism splits each attention block and each MLP so that every
  GPU computes a partial sum; one all-reduce per block joins them. 32 layers × 2 blocks + 1 for the vocab-parallel
  embedding = 65 (**prediction ✓**). The 9 broadcasts carry the step's metadata from rank 0 to the worker, and the
  SendRecv gathers the vocab-parallel logits to rank 0 for sampling (vLLM's design; I did not predict them).
- **Why the custom kernel beats NCCL by 7–9× at 8 KiB.** P2P is available (§2), so vLLM maps the other GPU's buffer
  into its own address space and does the whole reduction in one kernel: each GPU reads the peer's 8 KiB directly
  over PCIe, adds, and signals a flag. NCCL's SHM path makes two copies through host memory and runs its protocol on
  the CPU. In α–β terms: α drops from ~85 µs to ~10 µs. For a large message both are limited by the same PCIe link
  through the host bridge, ≈ 3.6 GB/s (β unchanged).
- **Arithmetic check:** 65 × 10–12 µs ≈ 0.7–0.8 ms of all-reduce per batch-1 step if the ranks were perfectly in
  step. The measured 1.2–1.4 ms of comm is larger: the NCCL broadcasts and SendRecv add ~0.14 ms, and the remainder
  is rank 0 waiting at the flag for rank 1 to arrive (skew). From rank 0's trace alone the two cannot be separated.
- **Why the prefill share is high and still harmless.** A prefill all-reduces tokens × 8 KiB, so it leaves the α
  regime: the one full 226-token prefill per run sends 1.77 MiB 65 times, 65 × 518–521 µs ≈ 34 ms (**arithmetic**
  from evidence §6b). Prefix caching keeps the others short (the 203-token shared prefix is cached), so most mixed
  forwards carry ~40–80 new tokens and 16.6–18.5 ms of comm. These forwards are rare: decode forwards are 78 % of the
  forward time in both runs, mixed 12 %, prefill-only 9–10 %. Over **all** forwards, communication is **4.7–6.2 %** of
  the time (evidence §6).
- **The GEMMs run at the memory roof.** 8.06 GB of weights per GPU in 29.5 ms is ≈ 273 GB/s, against the measured
  read roof of 269–270 GB/s in the same session (evidence §1). TP=2's decode is still weight-read bound, as H1 said
  for one GPU; splitting the weights is exactly what halves that time.

### 4.4 Scorecard against the p7e predictions (notes §9.4)

| Prediction | Measured | Verdict |
|---|---|---|
| vLLM uses its custom all-reduce | `cross_device_reduce_1stage` | ✓ |
| 65 all-reduces per forward | 65, plus 10 NCCL broadcast/SendRecv | ✓; ✗ (missed the 10) |
| Decode comm share 2–12 % (4–12 % in §3.2) | 4.0–4.7 % | ✓ |
| 1.0–5.8 ms of all-reduce per decode forward | 1.2–2.0 ms of comm | ✓ (low end) |
| Small all-reduce 15–89 µs | 10–12 µs | ✗ (faster) |
| Comm share at 4 req/s similar or lower | not measured | — |
| The batch-1 gap is mostly not comm | idle gaps 4.1 ms vs comm 1.3 ms per step; but this session's batch-1 TPOT is 39 ms, not p7b's 51 ms (§4.6) | partly ✓ |
| Export 30–300 MB, 0.5–5 min per rank | 70.5–75.7 MB on rank 0; rank 1 never finished | ✓ size; ✗ export |
| ≈ 1 GPU-h | 5.6 h | ✗ |

### 4.5 Why rank 1's trace never arrived, and why p7e cost 5.6 GPU-h (evidence §5)

- **What happened.** After `/stop_profile`, each TP rank builds its trace (with Python stacks) in host memory and
  writes it. Per run:
  - 1 req/s: rank 1's GPU memory was released 30–39 s after the stop; `server.log` records "Worker VllmWorkerProcess
    … died, exit code: −9" (killed) in two runs and "Engine process … died" in the third, where rank 0 died too
    (29 s). Rank 0 survived 107–123 s in the other two and wrote 70.5–75.7 MB.
  - 4 req/s: the 10 Hz telemetry sampler went silent for up to 1 184 s; the host was frozen. Workers were killed with
    −9 after 80–100 min in two runs.
- **Diagnosis (likely; the kernel log is not available):** the host ran out of memory. 31 GB, no swap (evidence §5),
  three vLLM processes, and two simultaneous trace exports. Without swap, Linux either kills a process at once or
  thrashes on file-backed pages until it does; both happened. P5/P6 single-GPU profiles exported fine, with one
  exporting process.
- **What I should have built:** the runner waited the full 20 minutes even after the processes were dead, and
  repeated the failing configuration three times. An export wait that stops when the server dies, and a series that
  stops after its first failed export, would have cost ≈ 1 h.

### 4.6 A session effect in TP=2 low-load TPOT (observation, unexplained; evidence §7)

| Session | Cards | Series | Measured requests per run | TPOT P50 |
|---|---|---|---|---|
| p7b | `9ece4097` + `f00129c2` | back to back, no profiler, 3 runs | 265 | 51.2–51.5 ms |
| p7d | `2545544d` + `0ed66512` | 1 req/s, profiler on, 3 runs | 10 | 45.0–46.1 ms |
| p7e | `3f4f1871` + `9e3f7810` | 1 req/s, profiler on, 3 runs | 4 | 38.9–39.4 ms |

The p7d and p7e values rest on 10 and 4 measured requests per run (the profiled windows were kept short), so each
is a small sample. The three runs within each session agree to within ~1 ms (evidence §7), but treat the gaps
between sessions as indicative.

The GPUs cannot explain a 1.3× spread: read roofs 267–270 GB/s and sustained clocks 510–645 MHz in all three
sessions (evidence §1), and decode is read-bound. The likely source is the host: a TP=2 step needs two worker
processes, a shared-memory broadcast of each step's inputs and the Python scheduler, so the CPU's speed shows up in
the idle gaps (4.1 ms in p7e). **This is a hypothesis.** The run metadata does not record the CPU model, so it cannot be tested from our
files. Consequence: TP=2 numbers from different sessions are not comparable to better than ~30 % at low load; the
capacity comparison in §3 is within one session.

---

## 5. P7-AC5: speech placement (O4(d))

### 5.1 Measurement (evidence §8)

| Placement | Session, LLM card | Capacity at the speech SLO | ASR compute P50 at the top passing point |
|---|---|---|---|
| Split: ASR on GPU 1, LLM-S on GPU 0 | p7d, `GPU-2545544d` | **20 users** [2.0, 2.245) req/s | 338–342 ms |
| Split (first search) | p7c, `GPU-d0d66ad8` | 10 users by protocol, bracket [1.0, 2.0) | 346–351 ms at 1.0 |
| Co-located on GPU 0, time-sliced | p7c, `GPU-d0d66ad8` | **2.7 users** [0.2735, 0.3282) | 448–470 ms |
| Co-located under CUDA MPS | p7c, `GPU-d0d66ad8` | **5.5 users** [0.547, 0.6564) | 537–539 ms |

- The split capacity's 2.0 req/s point is an edge: across p7c and p7d it passed 3 of 6 runs (P95 TTFT_speech
  1.439–1.575 s against 1.5 s); 2.245 req/s failed all 6.
- The 1.0 req/s anchor agrees across the two sessions (P95 TTFT_speech 0.858–0.934 s in p7d, 0.918–0.953 s in p7c).
  Sustained clocks: p7c LLM card 600 / 600 MHz, ASR card 600 / 615; p7d 570 / 510 and 600 / 585 (evidence §1).
- Split ÷ co-located: 20 ÷ 2.7 = **7.4×** (prediction 6–10× ✓), across two sessions (split p7d, co-located p7c).
  Within p7c alone the split search ended at 10 users by protocol (bracket [1.0, 2.0) req/s; 2.0 missed by 39 ms
  median), so the in-session ratio is **≥ 3.7×**. The cross-session value rests on the 1.0 req/s anchor agreeing
  between the sessions (above).
- **Run order (AC5 says "run last"):** the speech runs (p7c) did run after the LLM work that was planned before them
  (p7a, p7b). But two p7b LLM lines produced no data (an all-reduce bug and a deadlocked TP profile), and their
  re-runs (AC1 all-reduce in p7d, AC3 traces in p7d and p7e) came after p7c. No speech result depends on them.
- MPS probe: usable (prediction 60 % "not usable" ✗); MPS ÷ time-sliced 2.0× (prediction 1.4–2× ✓).

### 5.2 Explanation: one queue instead of two processes taking turns

- **Co-located** (P6's mechanism): the ASR and vLLM processes take turns on one GPU. Under load the ASR call slows
  from ~400 ms to 616 ms as decode work interleaves (evidence §8), and the speech SLO is set by the ASR's slowed tail.
- **MPS** lets the two processes' kernels run on the GPU at the same time instead of in alternating time slices. The
  ASR still slows (to 560 ms) because both share SMs and memory bandwidth, but there is no context-switch
  serialisation, so capacity doubles.
- **Split** removes the interference: ASR compute stays flat at 327–351 ms from 1.0 to 3.96 req/s. Capacity is then set
  by a single-server queue. With service time S ≈ 0.34 s, utilisation ρ = λS is 0.68 at 2.0 req/s and 0.76 at
  2.245 (**arithmetic**). The waiting time of an M/G/1 queue grows like ρ/(1 − ρ): ASR queue P95 is 400–490 ms at
  1.0 req/s, 980–1 130 ms at 2.0, 1 200–1 340 ms at 2.245, 1.6 s at 2.49 and 4.6–6.9 s at 2.98–3.96. The SLO falls exactly where the queue
  starts to explode: ρ ≈ 0.7. That is the classic queueing knee.
- **The next lever for speech** is therefore ASR batching on its own GPU (P6 measured dynamic(8) on a shared GPU), or a
  second ASR replica, not more LLM capacity: the LLM GPU is far from busy at 2 req/s (LLM-S best holds 11 req/s of
  text).

---

## 6. Hypothesis verdicts

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H6:** for LLM-L, two INT4 replicas give more capacity than FP16 TP=2; TP pays an all-reduce every layer over PCIe | **Refuted.** TP=2 FP16 90 users vs two INT4 replicas 32 (2.8×), same session. The all-reduce is paid every layer, but it costs 4.0–4.7 % of a decode step: vLLM's P2P kernel takes 10–12 µs per 8 KiB all-reduce. INT4-AWQ's per-stream compute cost on sm75 (3.2–3.6 ms vs 0.68 ms per stream; ≈ 3.3× after allowing for TP=2's higher clock) is what loses. | §3, §4 |
| H5 (INT4 helps a model that barely fits more than one that fits easily) — supplementary | **Supported in part.** INT4 is what lets LLM-L run on *one* T4 at all (16 users; FP16 does not fit), while for LLM-S it cut capacity to 0.57×. But with two GPUs, FP16 TP=2 beats INT4 by 2.8×. | §1, §3 |
| H1 (decode is memory-bound) — supplementary, under TP | **Consistent.** TP=2 batch-1 GEMMs read 8.06 GB per GPU at ≈ 273 GB/s, the measured read roof. | §4.3 |

---

## 7. The next bottleneck

- **For LLM-L TP=2,** the decode step is 80 % weight-read GEMM at the memory roof. Communication (3–6 %) and idle gaps
  (11 %) are the only other parts. The next lever is reading fewer bytes per step without the AWQ penalty: an INT8
  weight-only kernel or FP16 with a faster INT4 kernel (none on sm75 in vLLM 0.7.3), or more concurrent streams per
  step, which the TPOT SLO caps.
- **The idle gaps are the host's share** (4.1 ms of 37 ms at batch 1) and they vary by session (§4.6). That is where a
  better host CPU, or the V1 engine's lower per-step overhead, would show.
- **For two replicas of LLM-S,** the open search ended at the load generator, not the server: at 29 req/s our client's
  send-lag P99 exceeded 10 ms. The measurement harness is now the bottleneck at ≥ 200 users.
- **For speech,** the ASR queue on its own GPU (§5.2).

---

## 8. Threats to validity and disclosures

1. **GPU budget:** P7 used 25.4 GPU-h of batch steps (setup and download excluded; evidence §1) against 18. The
   overruns: p7b lost ≈ 2.4 h to a deadlocked TP profile and an all-reduce bug (both fixed); p7c's co-located searches
   ran 6.6 h at ~0.2–0.6 req/s (notes §8); p7e ran 5.6 h instead of ≈ 1 (§4.5). The student approved p7d and p7e while over
   budget.
2. **AC3 rests on rank 0 only, two runs, 1 req/s.** No rank-1 trace, no 4 req/s trace, and two repeats, not three.
   Rank 1's share should be similar (same kernels; its all-reduce waits on rank 0) — a **prediction**, not a
   measurement. Profiled runs are not latency points (SPEC §8).
3. **Cross-session comparisons:** F7 combines p7b capacities with the p7e comm share (different cards); the speech
   split (p7d) vs co-located (p7c) ratio crosses sessions, with the 1.0 req/s anchor agreeing. Each comparison names
   its cards and both sessions' sustained clocks.
4. **The TP=2 low-load TPOT varies by session** by up to 1.3× (§4.6), and the host CPU is not recorded.
5. **O1 strict** in the one-card F5 is cited from P4 (`p4-o1-dyn16-censored`, card `GPU-a0ffb577`), as P7-AC0(b)
   says, and drawn as censored.
6. **LLM-S two-replica capacity** is a lower bound: the search never closed because the client could not send
   29 req/s on schedule.
7. **Kaggle account** is not recorded for any P7 batch (`KAGGLE_ACCOUNT` was empty).
8. **Diagnosis of p7e** (host out of memory) is inferred from process deaths, telemetry starvation and the memory
   size; the kernel log was not available.
