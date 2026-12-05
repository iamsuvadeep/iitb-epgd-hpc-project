# Serving an LLM translator on a T4: from 0.24 to 114 users per GPU

**Author:** Suvadeep Ghosh · **Course:** ePGD AI & DS - HPC Elective · Capstone project report.
English→Hindi translation of FLEURS with Llama-3.2-3B on NVIDIA T4 GPUs (Kaggle).
**How to read the numbers:** every number cites the experiment (`results/<exp_id>/`) or run (`<exp_id>/<run_id>`) it
comes from. Appendix A maps each headline number to its runs, and the report build checks that every cited ID exists.
**(prediction)** marks a number I worked out *before* measuring it. **(arithmetic)** marks a number I computed
afterwards from measured inputs, to check a mechanism; it is not a measurement.

> **Summary.** I built a translation service and a load-testing harness, then made the service faster one HPC
> technique at a time on the same workload. The metric is how many concurrent users one GPU
> can serve at a latency SLO (P95 time to first token ≤ 1 s, P95 time per token ≤ 100 ms). On one T4 in one
> session, the plain Hugging Face baseline has a capacity of **0.238 users** (a calibrated trace replay of its
> measured service times, §5.1); vLLM with prefix caching and chunked prefill serves **113.8 users**, swept, on the
> same card: **478×** (`p7a-baseline-replay`, `p7a-fp16pc-chk-recheck`; card `GPU-3de20c73`, sustained SM clock
> 585 → 525 MHz, `p7a-roofs`). 478× is the ratio of the largest passing points of two discrete searches; their
> brackets allow 473–532×. Before the runs I had predicted ≈ 461× for this card's clock (§4.1). What surprised me most
> is *where* the factor came from: batch-1 decode was already within 1.5× of the memory roofline, so almost all of it
> came from queueing and scheduling, not from faster kernels. I wrote down seven hypotheses before the first GPU run
> and, from the batching phase on, committed numeric predictions before each GPU session (§4.1); three of the seven
> hypotheses turned out wrong at least in part, and §6.3 scores every prediction against the measurement.

![F5](figures/F5_waterfall.png)
*F5. One-card waterfall (strict capacity, relaxed capacity, output tokens/s at relaxed capacity), session p7a, card
`GPU-3de20c73`. Bars: baseline `p7a-baseline-replay` (trace replay), O1 `p7a-o1-dyn16-recheck` (strict cited from
`p4-o1-dyn16-censored`, another card), O2 `p7a-fp16-recheck`, + prefix `p7a-fp16pc-recheck`, + INT4
`p7a-int4pc-recheck`, + chunked prefill `p7a-fp16pc-chk-recheck`. Table and brackets in §5.3.*

## 1. Project objective

### 1.1 Problem statement
A translation service has two costs that pull against each other. Each user wants the first words of the
translation quickly; the operator wants as many users as possible on each GPU. Tokens per second alone does not
capture this: in §4.2 my own batching raised throughput about 5× and did not add a single interactive user. So I
measure both sides with one number, **concurrent users per GPU at a latency SLO**.

### 1.2 Metrics and the SLO
All latencies are measured by the client, on its own monotonic clock, from the streamed response:
- **TTFT** (time to first token) = arrival of the first non-empty token − time the request was sent;
- **E2E** = arrival of the last token − time sent;
- **TPOT** (time per output token) = (E2E − TTFT) ÷ (n_out − 1), i.e. the mean gap between the later tokens;
- **n_out** = output tokens, counted by re-tokenising the returned text, so every backend is counted the same way;
- **throughput** = output tokens/s over the measurement window; **quality** = chrF++ (primary) and BLEU against the
  Hindi references, plus WER for speech recognition.

The user model: a user sends one sentence every 10 s on average (Poisson arrivals), so N users offer λ = N/10
requests per second. The **capacity** is the largest N at which a run meets **P95 TTFT ≤ 1 s and P95 TPOT ≤ 100 ms**
with ≥ 99 % of requests succeeding (the *strict*, interactive tier). A *relaxed* tier (P95 TTFT ≤ 5 s, same TPOT
bound) is reported beside it for non-interactive use, such as subtitles prepared ahead, but never as the headline.
Speech mode uses P95 TTFT_speech ≤ 1.5 s, measured from the moment the whole audio clip has been uploaded.

### 1.3 Objectives
1. Build an honest baseline and a measurement harness that cannot flatter the server (open-loop load, one fixed
   workload, repeated runs).
2. Find the baseline's bottleneck with the roofline model, profiler traces and queueing theory.
3. Apply HPC techniques one at a time and explain each result: my own request batching; vLLM's continuous batching
   with a paged KV cache, prefix caching and chunked prefill; INT4 quantisation; 2-GPU placement; and a Whisper
   speech front-end as an extra stage.
4. Write the hypotheses down first: seven hypotheses (H1–H7) fixed before the first GPU run, with the arithmetic
   behind them (§4.1), each later confirmed or refuted with data (§6.2–6.3).

Out of scope: training, a user interface, text-to-speech.

## 2. Starting point / baseline

### 2.1 Initial system configuration
- **Model ("LLM-S"):** `meta-llama/Llama-3.2-3B-Instruct` in FP16: 3 212 749 824 parameters, i.e. 6.43 GB of weights
  as Hugging Face counts them (vLLM reports 6.02 GiB = 6.46 GB loaded). 28 layers, hidden size 3 072, grouped-query
  attention with 8 key/value heads of 128 dimensions.
- **Server (`hf_sequential`):** Hugging Face `generate` behind a small FastAPI server with an OpenAI-style streaming
  API. It serves one request at a time in arrival order, with eager PyTorch attention and the library's KV cache:
  the way a first prototype is usually written. It is an honest baseline, not a strawman (FP16, KV cache on, no
  artificial delays).
- **Prompt:** chat template + a fixed system prompt + two fixed few-shot pairs from FLEURS `dev` + the sentence:
  **234.9 tokens** on average, of which **203** are a prefix shared by every request
  (`results/workload/fleurs_en_hi_test.stats.json`). Greedy decoding, at most 256 new tokens, natural output length.
- **Workload:** FLEURS `en_us`/`hi_in` test sentences joined by `id`: 265 pairs. Load traces never repeat a sentence;
  longer traces draw from a 1 974-sentence text pool that passed a ±10 % prompt-length check
  (`results/workload/fleurs_en_load.stats.json`).

Every configuration in this report uses the same prompt builder, decoding settings and saved traces, so a
difference between two configurations comes from the serving system alone.

### 2.2 Baseline performance

| Metric (one T4) | Baseline | Source |
|---|---|---|
| Time per output token (TPOT), batch 1 | **39.1 ms** | `p3-baseline-svc` (3 runs, 265 sentences back to back) |
| TTFT at zero load | 109 ms | `p3-baseline-svc` |
| Mean service time per sentence | **2.77 s** (mean 69.0 output tokens, 0 % hit the 256 cap) | `p3-baseline-svc` |
| Quality | chrF++ 42.92, BLEU 18.20 | `p3-baseline-svc` |
| **Strict capacity** | **0.24 users** (0.0243 req/s, P3 card); **0.238** on the headline card | `p3-baseline-replay`, `p7a-baseline-replay` |
| Relaxed capacity | 1.36 users (P4 card); 1.35 on the headline card | `p4-baseline-replay`, `p7a-baseline-replay` |
| Output tokens/s at relaxed capacity | 9.3 (derived) | `p7a-baseline-replay` |
| P95 TTFT at 0.5 users (0.05 req/s) | 1.21–1.27 s: **fails** the SLO in all 3 runs | `p3-baseline-lowload` |

A quarter of a user means that if even four people shared this GPU, more than 5 % of their requests would wait over
a second for the first word, yet at that load the GPU is busy only ~7 % of the time. Explaining that mismatch (§5.2)
set the direction of the whole project. The capacity comes from replaying measured service times through the arrival
trace, because a real sweep would have cost ~14 GPU-h **(prediction)**; §5.1 describes the method and its validation.

## 3. Hardware specifications and system configuration

All reported numbers come from NVIDIA T4 GPUs on Kaggle; I wrote and tested the code on a laptop. Because hardware
differs between groups (and, it turned out, between T4s), I measured the roofs of every card in every session
instead of trusting the datasheet.

| Component | Datasheet / configuration | Measured on the headline card (`p7a-roofs`, `GPU-3de20c73`) |
|---|---|---|
| GPU | NVIDIA Tesla T4: Turing TU104, compute capability 7.5 (sm75), 40 SMs, 2 560 CUDA cores, 320 Tensor Cores, boost clock up to 1 590 MHz, 70 W board power, PCIe Gen3 x16 | 2 per Kaggle machine; one used unless stated |
| GPU memory | 16 GB GDDR6, 320 GB/s | copy **232.6 GB/s** (73 % of datasheet); streaming read **269.7 GB/s** (84 %) |
| FP16 Tensor Core peak | 65 TFLOP/s | burst **43.3 TFLOP/s** (2048³ matmul); 60 s sustained **30.3 → 28.4 TFLOP/s** (session start → end) |
| Clock under sustained load | up to 1 590 MHz | **585 → 525 MHz** SM clock at ~66 W; software power cap active in 100 % of samples; 70 → 77 °C |
| Ridge point | 203 FLOP/byte (65 T ÷ 320 G) | 186 FLOP/byte (43.3 T ÷ 232.6 G) |
| Host | Kaggle VM, x86-64, 31.35 GB RAM, driver 580.178.04 (`p7a-fp16pc-chk-recheck` metadata) | CPU model and core count not recorded (a few vCPUs) |
| GPU–GPU link | two T4s behind the CPU's PCIe host bridge (`nvidia-smi topo`: PHB), no NVLink | NCCL all-reduce: 88.9 µs for 8 KiB, 4.0 GB/s for large messages (`p7d-allreduce/20261114T174226-697a6b7`) |
| Development machine | Apple M1, 8 GB unified memory, macOS 13.2, PyTorch MPS, dev model Qwen2.5-0.5B | code and tests only; never compared with GPU numbers |

**How I measured the roofs.** Bandwidth: a 1 GiB FP16 device-to-device copy, far larger than the 4 MB L2 cache
(bytes moved = 2 × size, since each byte is read and written once), and a streaming read (a `sum` over the same
tensor, bytes = size). Every timing is bracketed by device synchronisation. Compute, three measurements:
- **burst:** a 2048³ FP16 matmul, the best of the short test;
- **large-matmul rate:** the median of the short test's largest matmul (8192³), measured in every session;
- **60 s sustained** (from P7 on): continuous 8192³ matmuls for 60 s with the SM clock, power, temperature and
  throttle reasons sampled alongside.

The burst test finishes before the 70 W power cap engages, so it reads ~41–43 TFLOP/s on every card; only the 60 s
test tells a slow card from a fast one, which is why every capacity in this report is labelled with its card and busy
clock. The short and 60 s 8192³ measurements are not the same number (on the headline card 19.6 vs 28.4 TFLOP/s at
session end, `p7a-roofs/20261112T231007-8b850d0`), so I keep the word *sustained* for the 60 s test only. Earlier
sessions' cards, used for the calculations in §4.1, measured copy roofs of 239.2 GB/s (P3,
`p3-roofs/20261109T184640-9bc91b5`) and 235.4 GB/s with a 21.4 TFLOP/s large-matmul rate (P4,
`p4-roofs/20261110T064938-7af9183`).

**Software.** Python 3.11, PyTorch 2.5.1 (CUDA 12.1), transformers 4.57.6 for my backends and the measurement path;
vLLM 0.7.3 (V0 engine, CUDA graphs, xFormers attention) in its own pinned environment. A T4 has no bf16, FP8 or
FlashAttention-2, so everything runs in FP16. Kaggle allows ~30 GPU-h per week and ≤ 12 h per session.

**Other models.**

| Role | Model | Size | Notes |
|---|---|---|---|
| LLM-S INT4 | `casperhansen/llama-3.2-3b-instruct-awq` | 2.14 GiB loaded | AWQ, 4-bit, group size 128 |
| LLM-L FP16 | `meta-llama/Llama-3.1-8B-Instruct` | 16.06 GB | does not fit one T4 (≈ 14.6 GiB usable) |
| LLM-L INT4 | `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` | 5.37 GiB loaded | fits one T4 |
| ASR | `openai/whisper-large-v3-turbo` FP16 | 32 encoder layers (d = 1 280), 4 decoder layers | every clip padded to a 30 s window |

Model revisions are pinned and recorded in every run's `meta.json`.

**What the hardware meant for my results.** Under sustained load every T4 I was given sat at its 70 W power cap, far
below its boost clock, and different cards settled at busy clocks up to ~2× apart (§6.5). So every absolute capacity
carries its card, every improvement *ratio* comes from one card in one session (F5), and for other hardware the
ratios and roofline-normalised numbers (e.g. "1.05× the memory roofline") carry over better than user counts.

## 4. Approaches attempted

I worked in phases, and each phase was checked against written acceptance criteria before the next one started:

| Phase | Finished (2026) | What I did | GPU-h |
|---|---|---|---|
| P1–P2 | 9 Nov | harness on the M1: open-loop load generator, metrics, traces, baseline server; Kaggle smoke test | 0.58 |
| P3 | 10 Nov | baseline on a T4: roofs, service times, profiling, replay capacity | ≈ 4.35 |
| P4 | 10 Nov | O1: my own request batching | ≈ 6.4 |
| P5 | 11 Nov | O2/O3: vLLM, prefix caching, chunked prefill, INT4 | ≈ 9.35 |
| P6 | 12 Nov | speech front-end; P5 re-checked with longer measurement windows | ≈ 10.4 |
| P7 | 15 Nov | one-card waterfall; two GPUs; speech placement | ≈ 25.4 |
| P8 | 15 Nov | figures, report, fresh-clone reproduction | 0 |

I started with seven hypotheses, written into my project specification before the first GPU run. The numbers behind
them were worked out in two different ways, and I keep the two apart:
- **H3–H7, chunked prefill and the headline ratio** (P4's batching onwards): before each GPU session I worked out what
  the hypothesis implied in numbers, using the roofs measured so far, and committed those predictions to the
  repository before the session ran. These are marked **(prediction)**.
- **H1 and H2** (P3 and P4): the statements and their thresholds (1.5×, ≥ 10×) were fixed in advance, but the roofline
  numbers below use the roofs measured in the *same* session as the latencies, and I committed them only after that
  session's results were in. They are marked **(arithmetic)**: correct calculations from measured inputs, but not
  predictions made blind.

§4.1 gives that reasoning; §4.2–4.8 then follow the same pattern for each approach: what I expected, what I changed,
what I measured, and why.

### 4.1 Hypotheses and the arithmetic behind them

**Inputs to the calculations.**

| Quantity | Value | How I got it |
|---|---|---|
| LLM-S weights | 3 212 749 824 params × 2 B = **6.425 GB** (FP16) | backend statistics, `p3-baseline-svc/20261109T184653-9bc91b5` |
| KV cache per token | 28 layers × 2 (K, V) × 8 KV heads × 128 dims × 2 B = **114 688 B** (112 KiB) | model configuration |
| FLOPs per token | ≈ 2 × params = **6.4 GFLOP** (one multiply + one add per weight) | standard dense-transformer count |
| Prompt / shared prefix / output | 234.9 / 203 / 69.0 tokens (mean) | `results/workload/fleurs_en_hi_test.stats.json`, `p3-baseline-svc` |
| Bandwidth roof (copy) | 239.2 GB/s (P3 card), 235.4 GB/s (P4 card) | `p3-roofs/20261109T184640-9bc91b5`, `p4-roofs/20261110T064938-7af9183` |
| Compute roof | 21.4 TFLOP/s large-matmul rate (8192³), ~42 burst (P4 card) | `p4-roofs/20261110T064938-7af9183` |
| Usable GPU memory | 14.56 GiB of the 16 GB | vLLM start-up probe on Kaggle (`results/kaggle-logs/`) |

**H1: batch-1 decode is memory-bound.** *Claim:* at batch 1, TPOT is within 1.5× of weight bytes ÷ measured
bandwidth.
- *Reasoning.* At batch 1 each decode step multiplies one activation vector by every weight matrix (a GEMV). Each
  2-byte weight is read once and used for 2 FLOPs, so the arithmetic intensity is ≈ **1 FLOP/byte**, about 200×
  left of the T4's ridge (203 FLOP/byte). The tensor cores will be idle almost all the time; the floor is the time
  to stream the weights from DRAM once per token.
- *Arithmetic.* Written in advance with the datasheet: 6.4 GB ÷ 320 GB/s ≈ 20 ms. With the roof measured in the
  same session as the baseline: 6.425 GB ÷ 239.2 GB/s = **26.9 ms** per token (copy roof) or 23.8 ms (read roof)
  **(arithmetic)**. The 34 % gap between 20 and 26.9 ms is why I insisted on measured roofs. The KV cache adds
  114 688 B × ~300 tokens ≈ 34 MB per step, 0.5 % of the weights, so I ignored it.
- *Why 1.5×.* Eager PyTorch also runs norms, rotary embeddings, attention and sampling as separate small kernels,
  and I expected their launch overhead to cost tens of percent, not 2×.
- *Side calculations.* Prefill is the opposite case: 2 × 3.21 G × 234.9 tokens = 1.51 TFLOP over 6.4 GB of weights,
  an intensity of 235 FLOP/byte, right of the ridge, so **compute-bound**: 35 ms at the burst roof, 62 ms at that
  card's ~24 TFLOP/s large-matmul rate. Service time per sentence S ≈ TTFT + n_out × TPOT ≈ 0.06 + 67 × 0.0269 ≈
  **1.9 s at the roofline** (67 = mean length of the Hindi references) **(arithmetic)**.

**H2: batching amortises the weight reads.** *Claim:* decode step time grows sub-linearly with batch size B, so
output tokens/s rises **≥ 10×** from B = 1 to B = 32.
- *Reasoning.* In a batch of B sequences one weight read serves B tokens; only the KV-cache bytes and the FLOPs grow
  with B. So the step time is the larger of two terms:
  time(B) ≥ max( (W + B · ctx · kv) ÷ BW , 2 · N · B ÷ F ),
  with W = 6.43 GB, N = 3.21 G params, kv = 114 688 B per context token, BW = 235.4 GB/s, F = 21.4 TFLOP/s.
- *Arithmetic.* B = 1 (ctx ≈ 255): 27.3 ms of weights + 0.12 ms of KV, against 0.3 ms of math. B = 32: 31.7 ms.
  B = 64 (ctx ≈ 285): 27.3 + 8.9 ms of bytes against 19.2 ms of math, still memory-bound. Setting the two terms equal,
  W/BW = B · (2N/F − ctx · kv/BW) = B · (0.300 − 0.139) ms, gives the compute crossover at **B ≈ 170**. Tokens/s from
  B = 1 to 32: 32 × 27.4 ÷ 31.7 ≈ **28×** at the roofline **(arithmetic**, with the P4 session's roofs**)**.
- *The ≥ 10× bar.* It was fixed in advance from the simple argument that the weights dominate the bytes moved. The
  roofline arithmetic, done in the P4 session, shows the hardware alone allows ~28×, so the bar left plenty of room
  for software overhead. That the measurement still missed it is what made the result interesting (§4.2).

**H3: scheduling granularity matters.** *Claim:* continuous batching with a paged KV cache serves more users at the
SLO than my own request-level batching, because it removes padding and head-of-line blocking.
- *Reasoning.* A request-level batcher cannot add a request to a running batch. A batch lasts as long as its
  *longest* output, ~100+ tokens × ~40 ms ≈ **4–5 s**, so a request that arrives mid-batch waits ~2 s on average for it
  to finish: twice the whole 1 s TTFT budget. Continuous batching admits a newcomer at the next decode step, so its
  wait drops to one step (~30–50 ms) plus its own prefill (~80 ms).
- *Arithmetic for O1.* Before the O1 runs I ran a discrete-event simulator of my batching policies on a virtual clock
  (the server's own scheduler code, with step times from the roofline plus measured batch-1 overhead). It predicted:
  strict tier **unchanged** (censored, "< 0.5 users"; P95 TTFT 1.27 s at 0.05 req/s for dynamic batching), relaxed
  tier **11.8 users** (dynamic) / 4.9 (static) **(prediction)**; refitted on the first batch's measurements, 6.59 /
  3.42 users.
- *Arithmetic for vLLM.* Prefill takes ~80 ms of GPU per request, so at λ req/s it occupies a fraction 0.08 λ of the
  GPU and each decode step stretches to TPOT ≈ step ÷ (1 − 0.08 λ). With a ~35 ms step this reaches 100 ms near λ ≈
  6–7 req/s: **55–70 users** strict, against < 0.5 for O1 **(prediction)**.

**H4: prefix caching.** *Claim:* the shared few-shot prefix is a large part of every prompt, so caching it lowers
P50 TTFT under load.
- *Reasoning.* 203 of 234.9 prompt tokens (86 %) are identical in every request, so their KV could be computed once
  and reused.
- *Arithmetic.* vLLM caches whole 16-token blocks, so ⌊203 ÷ 16⌋ = 12 blocks = **192 tokens** can be reused and ~43
  tokens remain per request; predicted hit rate 0.80–0.86. Prefill work falls from 235 × 6.4 GFLOP = 1.5 TFLOP
  (≈ 70 ms at 21.4 TFLOP/s, ~80 ms with overhead) to 43 × 6.4 GFLOP ≈ 0.28 TFLOP ≈ **13 ms**. So P50 TTFT at 4 req/s:
  **0.10–0.20 s without, 0.04–0.08 s with** the cache, and capacity up 2–3× because prefill looked like the largest GPU
  cost per request **(prediction)**.
- *Chunked prefill (not one of the seven, but predicted the same way).* With the prefix cache each prefill is only
  ~43 uncached tokens, so there seemed to be little left for chunking to split: capacity **within ±10 %**
  **(prediction)**.

**H5: quantisation is a memory lever.** *Claim:* INT4 weights free memory for the KV cache; INT4 should help a model
that barely fits (LLM-L) more than one that fits easily (LLM-S); batch-1 latency on a T4 may *not* improve, because
dequantisation costs compute.
- *Memory arithmetic (LLM-S).* AWQ with group size 128: ~2.8 G quantised weights × 0.5 B + scales ≈ 1.46 GB, plus the
  FP16 embedding table 128 256 × 3 072 × 2 B = 0.79 GB, ≈ **2.1 GiB** against 5.99 GiB. KV budget at 90 % memory
  utilisation: 14.56 × 0.90 = 13.10 GiB − weights − ~0.05 GiB − 1.4–2.0 GiB of activations = 5.1–5.7 GiB in FP16
  (48–53 k tokens) vs 8.9–9.6 GiB in INT4 (84–89 k tokens): **1.7–1.8× more KV** **(prediction)**.
- *Does memory bind?* 48 k tokens ÷ ~300 tokens per request ≈ 160 concurrent requests. I expected the SLO to bind far
  below that, so for LLM-S my first prediction was **capacity unchanged**. After the first vLLM session showed the
  capacity was set by decode step time, I revised it before the next session to **+10 % to +50 %**: a decode step
  that reads 2.8× fewer bytes should be faster **(prediction)**.
- *Batch 1.* Roofline 2.25 GB ÷ 235.4 GB/s = 9.6 ms; the T4 has no fast INT4 kernel (Marlin needs sm80), so I allowed
  for a poor fraction of bandwidth: **TPOT 14–22 ms**, faster than FP16's ~29 ms, contrary to H5's caveat
  **(prediction)**.
- *LLM-L.* 8.03 G params × 2 B = 16.06 GB in FP16 exceeds the 14.56 GiB (15.6 GB) usable, so FP16 needs two GPUs; at
  ~5.7 GB INT4 fits one with room for KV.

**H6: multi-GPU.** *Claim:* for LLM-L, two INT4 replicas (one per GPU, behind my balancer) serve more users than FP16
tensor parallelism (TP=2) across the two T4s.
- *The original reasoning.* TP=2 splits every weight matrix across the GPUs, so it needs two all-reduces per layer
  (after attention and after the MLP): 2 × 32 layers + 1 = **65 per forward**, over PCIe with no NVLink. Replicas
  never talk to each other, and each reads only ~5.7 GB of INT4 weights instead of 8.03 GB of FP16 per GPU.
- *Batch-1 arithmetic (before the P7 runs).* TP=2: 8.03 GB per GPU ÷ 235 GB/s = 34.2 ms × 1.03 (vLLM's measured
  overhead on LLM-S) + 64 all-reduces × ~25 µs ≈ 1.6 ms → **36–44 ms**. INT4: 3.63 GB of AWQ weights ÷ 235 GB/s × 1.77
  (INT4's measured distance from its roofline on LLM-S) + the 1.05 GB FP16 output layer ÷ 235 GB/s → **28–38 ms**.
  At batch 1, INT4 replicas looked better: that is where H6 came from.
- *Under load (after P5, before P7).* By then P5 had shown that capacity is set by how much each extra stream adds to
  the step (§5.3): 1.01 ms for FP16 + chunked prefill, 2.26 ms for INT4-AWQ on LLM-S. Scaled by FLOPs per token per
  GPU (8.03 ÷ 3.21 ÷ 2 = 1.25 for TP=2; ×2.5 for a whole 8B model on one GPU): TP=2 ≈ 1.26 ms per stream from a ~31 ms
  base, INT4 ≈ 5.7 ms per stream from ~26 ms. At a P50 TPOT of 80 ms: (80 − 31) ÷ 1.26 ≈ **39 streams** for TP=2 vs
  (80 − 26) ÷ 5.7 ≈ **10 per INT4 replica**, 20 for two. So before the runs I predicted **H6 refuted: TP=2 ≈ 2–5×
  the two replicas**, with 4–12 % of a step in all-reduce **(prediction)**.

**H7: the speech pipeline.** *Claim:* in speech mode on one GPU, LLM decode dominates GPU time, and Whisper's encoder
costs a fixed ~30 s window per clip, whatever the audio length.
- *Encoder arithmetic.* Whisper pads every clip to 30 s: 3 000 mel frames, 1 500 positions after the stride-2
  convolution. 32 layers × 12 d² weights (d = 1 280) ≈ 629 M parameters, so 2 × 629 M × 1 500 ≈ 1.89 TFLOP of GEMMs
  plus 4 × 1 500² × 1 280 × 32 ≈ 0.37 TFLOP of attention ≈ **2.3 TFLOP per clip**, independent of the real length.
  Each weight is reused 1 500 times, far right of the ridge (~180 FLOP/byte), so it is compute-bound: **90–150 ms**
  per clip. With a mean test clip of 9.73 s, 1 − 9.73/30 ≈ **68 %** of those FLOPs process padding **(prediction)**.
- *Decoder.* 4 layers, ~0.34 GB per token, a 1.5 ms roofline, but eager Hugging Face launches 100+ small kernels per
  step: **6–10 ms per token**, 0.17–0.29 s per clip **(prediction)**.
- *Share of GPU time.* Per request the LLM decodes ~69 tokens at ~29 ms ≈ 2.0 s, against ~0.26–0.44 s of ASR, so at
  zero load the LLM should hold ~80–90 % of the GPU time **(arithmetic)**. Under load, decode steps are shared by
  several streams but ASR is not, so the LLM's share falls; at 3 req/s I predicted **55–75 %** **(prediction)**.
- *Capacity.* If ASR is a queue with S ≈ 0.37 s (M/D/1), it saturates around ρ ≈ 0.55–0.7: **1–2 req/s (10–20 users)**
  at batch 1, with time-slicing slowing ASR by 1.2–1.6× **(prediction)**.

**The headline ratio (before the final waterfall session).** The earlier sessions had shown vLLM capacity scaling
with the card's busy SM clock f (best configuration ≈ 0.168 f users per MHz) while the baseline, bound by memory
bandwidth, did not. So I predicted the headline ratio as 0.168 f ÷ 0.24: ≈ 350× at 500 MHz, ≈ 700× at 1 000 MHz, and
**≈ 461×** at the 659 MHz this card turned out to run at **(prediction)**.

### 4.2 O1: my own request batching (P4)
**Expectation (H2, H3).** Tokens/s ≥ 10× from B = 1 to 32 (~28× at the roofline); relaxed capacity up several-fold;
strict capacity unchanged because of head-of-line blocking.
**Change.** `hf_batched` runs one decode loop over a batch: static (B = 16, 2 s timeout) or dynamic (take everything
waiting, up to 16). Prompts are left-padded to the longest in the batch. A batch runs to completion; nobody joins it.
**Measurement.** Offline batch benchmark, all rows active, median of 3 runs (`p4-batchbench/20261110T065224-7af9183`):

| B | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| step (ms) | 35.5 | 36.4 | 40.6 | 49.8 | 73.6 | 115.0 | 196.5 |
| roofline (ms, arithmetic) | 27.4 | 27.5 | 27.8 | 28.4 | 29.5 | 31.7 | 36.2 |
| measured ÷ roofline | 1.29 | 1.32 | 1.46 | 1.75 | 2.49 | 3.62 | 5.43 |
| decode tokens/s | 28.2 | 54.9 | 98.6 | 160.6 | 217.3 | 278.3 | 325.7 |

![F1](figures/F1_batch_p4-batchbench_20261110t065224-7af9183.png)
*F1. Decode step time and output tokens/s vs batch size (LLM-S, one T4), against the roofline from the same session's
roofs (`p4-batchbench`, 3 repeats).*

The weight GEMMs stay at 27.7–28.1 ms at every B (the weights are shared, as predicted), but the step grows 1.7–2.5 ms
per sequence because eager attention copies the KV cache, ~9× its own bytes per step. Tokens/s rise
278.3 ÷ 28.2 = **9.87×** from B = 1 to 32: **H2 refuted, narrowly**, by the software stack, not the hardware.
Relaxed capacity: dynamic(16) serves **6.0 users** against the baseline's 1.36 (4.4×; `p4-o1-dyn16-sweep`,
`p4-baseline-replay`), static(16) 3.0 (`p4-o1-static16-sweep`); 7.0 on the headline card (`p7a-o1-dyn16-recheck`).
The refitted simulator had predicted 6.59 and 3.42 users, which on the search grid land at 6.0 and 3.0: the sweeps
landed exactly there. Strict
capacity: **no gain**, "< 0.5 users, censored", for both policies: already at 0.05 req/s the median P95 TTFT is
1.66 s (`p4-o1-dyn16-censored`, `p4-o1-static16-censored`). Padding plus finished-but-still-computed rows waste
1.5–11 % of computed tokens at the sweep points (mean batch only 1.1–3.5) and 30–31 % in the offline benchmark at
B ≥ 8, where the longest output in a batch is longer (`p4-o1-dyn16-sweep`, `p4-batchbench`).
**Why.** Head-of-line blocking: at capacity 97 % of arrivals wait a median 1.74 s for the running batch to finish
(HoL figure). Quality is unchanged within ±0.2 chrF++ (5–6 % of outputs differ by FP16 rounding; every run of
`p4-o1-dyn16-sweep` and `p4-o1-static16-sweep` against `p3-baseline-svc/20261109T184653-9bc91b5`).

![HoL](figures/HoL_p7a-o1-dyn16-recheck_20261112t214942-8b850d0.png)
*Head-of-line blocking in O1: TTFT of requests that arrived while a batch was running vs at an idle server
(`p7a-o1-dyn16-recheck/20261112T214942-8b850d0`).*

**Lesson:** throughput is not capacity; what mattered was *when a new request can start*.

### 4.3 O2: continuous batching with a paged KV cache (vLLM)
**Expectation (H3).** A wait of 1–2 s for the rest of a batch becomes a wait of one step; 55–70 users strict.
**Change.** The same model served by vLLM in FP16. It re-forms the batch at every decode step (continuous batching),
keeps the KV cache in 16-token pages so sequences of different lengths need no padding (PagedAttention), and replays
decode steps as CUDA graphs. Same API, client and traces; every vLLM run uses the same `max_model_len`,
`max_num_seqs` and greedy decoding, with CUDA graphs on.
**Measurement.** Strict capacity goes from censored (< 0.5) to **50 users** on the P5 card (`p5b-fp16-sweep-strict`)
and **35.2 users** on the headline card (`p7a-fp16-recheck`). At vLLM's first failing point P95 TTFT was ≤ 0.35 s
(`p5b-fp16-sweep-strict`), against O1's 1.66 s at 0.05 req/s. Same-card batch-1 TPOT: 29.0 ms (vLLM) vs 40.1 ms (HF)
(`p5b-fp16pc-svc`, `p5b-hf-svc`). KV pool: 3 428 pages of 16 tokens = 54 848 tokens (`p5b-fp16pc-svc`), slightly
above my 48–53 k-token prediction (activations took less memory than I allowed).
**Why.** A new request now waits for one step (~30–50 ms), not a batch, and CUDA graphs remove the launch gaps of
the baseline (§5.2): batch-1 decode reaches 1.05× the copy roofline. From here on **strict = relaxed**: every vLLM
capacity is set by P95 TPOT crossing 100 ms, i.e. by how much each extra user slows everybody (§5.3), not by TTFT.
**H3 confirmed.** My 55–70-user estimate was the right order of magnitude but high: I had modelled prefill as the
only thing stretching the step, and ignored that each extra decode stream also costs time (§5.3).

### 4.4 Prefix caching
**Expectation (H4).** Hit rate 0.80–0.86; P50 TTFT at 4 req/s 0.10–0.20 s → 0.04–0.08 s; capacity 2–3×.
**Change.** vLLM's automatic prefix caching.
**Measurement.** 192 of the 203 prefix tokens are reused (hit rate 0.839–0.841 in every run). P50 TTFT at 4 req/s
falls 141 → 69 ms (`p5b-fp16-sweep-strict`, `p5b-fp16pc-sweep-strict`), both inside my predicted ranges. Capacity rises
35.2 → **78.1 users**, **≈ 2.2×** (2.0–2.7× within the brackets; `p7a-fp16pc-recheck`). **H4 confirmed.**
**Why the capacity gain is so large.** Without chunking, vLLM V0 runs each prefill as its own forward pass and every
decoding stream waits for it. Shorter prefills mean shorter stalls, so the TPOT cost of each extra stream falls from
2.09 to 1.26 ms (§5.3).

### 4.5 Chunked prefill
**Expectation.** Within ±10 %: prefix caching had already removed most prefill tokens.
**Change.** vLLM's chunked prefill (512-token budget per step), which mixes prefill chunks into decode steps instead
of running prefills alone.
**Measurement.** **113.8 users**, **≈ +46 %** over prefix caching on the headline card (1.21–1.62× within the
brackets; `p7a-fp16pc-chk-recheck`); +80 % in P5 on another card (`p5b-fp16pc-chk-sweep-strict`). This is my best
configuration.
**Why my prediction was wrong.** The profiles (`p5c-fp16pc-profile` vs `p5c-fp16pc-chk-profile`) show that a
~46-token prefill run alone costs **37 ms of GPU time**, a whole weight read, and these stalls held up every decode
for 31–36 % of the GPU's busy time. Folded into a decode step, the same prefill adds 3–4 ms. My mistake is visible in
my own H4 arithmetic: I priced a 43-token prefill by its FLOPs (≈ 13 ms). But 43 tokens use each weight byte only
~43 times, an intensity of ~43 FLOP/byte, left of the ridge, so a standalone 43-token prefill is *memory-bound* and
costs at least one full weight read, ≥ 27 ms **(arithmetic)**. I had counted prefill *tokens*; the real cost was the
*number of separate weight reads*. In a memory-bound regime, bytes moved are the cost, not FLOPs.

### 4.6 O3: INT4 weight quantisation (AWQ)
**Expectation (H5).** ~2.1 GiB of weights, 1.7–1.8× more KV, batch-1 TPOT 14–22 ms, capacity +10–50 %.
**Change.** The AWQ INT4 checkpoint of LLM-S, served by vLLM with prefix caching.
**Measurement.**

| LLM-S, one card | FP16 + prefix | INT4-AWQ + prefix | Source |
|---|---|---|---|
| Weights | 6.02 GiB (6.46 GB) | **2.14 GiB** (2.30 GB) | `p5b-fp16pc-svc`, `p5b-int4pc-svc` |
| KV pool | 3 428 pages (54 848 tokens) | 5 698 pages (91 168 tokens): **1.66×** | same |
| Batch-1 TPOT | 29.0 ms | **17.3 ms** | same |
| Capacity, headline card | 78.1 users | **44.3 users** (≈ 0.57×, 0.47–0.63×) | `p7a-fp16pc-recheck`, `p7a-int4pc-recheck` |
| chrF++ | 42.88–42.92 | 41.43 (−1.48) | `p5b-int4pc-svc` |

![F4](figures/F4_memory_p5.png)
*F4. GPU memory breakdown, FP16 vs INT4, one card (`p5b-fp16pc-svc`, `p5b-int4pc-svc`).*

The memory and batch-1 predictions held (and H5's batch-1 caveat was wrong), but capacity *dropped* when I had
predicted a gain.
**Why.** Memory was never the binding resource: at capacity the KV cache was only 4–19 % full (vLLM's own log lines
in the P5 sweeps). And the AWQ GEMM on sm75 (no Marlin kernel before sm80) unpacks the 4-bit weights to FP16 for every
16-row tile of the batch, so its work grows with the batch: 2.26 vs 1.26 ms per extra stream. The TPOT lines cross at
~18 streams (inside both fitted ranges), below the 40–60 streams at the SLO, so under load the INT4 step is
compute-bound on dequantisation. **Lesson:** optimising a resource that is not the bottleneck can hurt.

### 4.7 O4: two GPUs (P7)
**Expectation (H6).** Originally: two INT4 replicas beat TP=2. Revised before the runs (§4.1): TP=2 ≈ 2–5× the
replicas, all-reduce 4–12 % of a step.
**Change.** On one 2×T4 machine (session p7b): FP16 TP=2; one INT4 replica; two INT4 replicas behind my
least-outstanding-requests balancer; and one and two replicas of the best LLM-S configuration. Every LLM-L
configuration uses the best LLM-S settings (prefix caching, chunked prefill).
**Measurement: the link.** Topology PHB (both T4s behind the CPU's PCIe host bridge), peer-to-peer reported
available, NCCL 2.21.5 chose its shared-memory path (`p7d-allreduce/20261114T174226-697a6b7`):

| All-reduce message | 8 KiB | 256 KiB | 2 MiB | 64 MiB |
|---|---|---|---|---|
| time per all-reduce | 88.9 µs | 128.0 µs | 577.2 µs | 16 792 µs |
| bus bandwidth | 0.09 GB/s | 2.05 GB/s | 3.63 GB/s | **4.00 GB/s** |

In α–β terms (t(n) = α + n/β): below 64 KiB the time stays at 85–90 µs whatever the size, so **α ≈ 85 µs**; above
8 MiB it grows linearly at **β ≈ 4.0 GB/s** **(arithmetic)**. A batch-1 decode all-reduce carries one token × 4 096 ×
2 B = 8 KiB, so it is pure latency. I had predicted 15–40 µs for 8 KiB (2.2–5.9× too optimistic) and 3–8 GB/s for
large messages (right).

**Measurement: capacity** (`p7b-l-fp16tp2-sweep`, `p7b-l-int4-1rep-sweep`, `p7b-l-int4-2rep-sweep`,
`p7b-s-best-1rep-sweep`, `p7b-s-best-2rep-sweep`; cards `GPU-9ece4097` + `GPU-f00129c2`):

| Configuration | GPUs | Capacity (strict = relaxed) | Batch-1 TPOT P50 | Weights / KV per GPU | chrF++ |
|---|---|---|---|---|---|
| LLM-L FP16, TP=2 | 2 | **90 users** [9.0, 10.0) req/s | 51.2–51.5 ms | 7.51 / 5.43 GiB | 47.52 |
| LLM-L INT4-AWQ, one replica | 1 | 16 users [1.6, 1.8) | 46.7–47.1 ms | 5.37 / 6.51 GiB | 45.97 |
| LLM-L INT4-AWQ, two replicas + balancer | 2 | **32 users** [3.2, 3.6) | (as above) | (as above) | (as above) |
| LLM-S best, one replica | 1 | 112.5 users [11.25, 12.5) | | | |
| LLM-S best, two replicas | 2 | **≥ 200 users** (search open) | | | |

![F7](figures/F7_multigpu.png)
*F7. Multi-GPU capacity, scaling efficiency and TP=2 comm share (capacities p7b, cards `GPU-9ece4097` +
`GPU-f00129c2`; comm share p7e, rank 0).*

**H6 refuted**: TP=2 wins 2.8×, inside my revised 2–5× (`p7b-l-fp16tp2-sweep`, `p7b-l-int4-2rep-sweep`). Scaling
efficiency, capacity(2 GPUs) ÷ (2 × capacity(1 GPU)) on the same machine: INT4 replicas 32 ÷ (2 × 16) = **1.00**
(predicted 0.85–1.0); LLM-S ≥ 200 ÷ (2 × 112.5) = **≥ 0.89**, a lower bound, because the next probe exceeded my load
generator's own send-lag limit. My balancer adds only +2.3 ms P50 TTFT (M1 check, `p7-lb-direct`, `p7-lb-1rep`). Both
batch-1 TPOTs came out slower than predicted (51 vs 36–44 ms; 47 vs 28–38 ms), but the ranking, and therefore the
verdict, was right.
**Why: communication was cheap.** In profiled TP=2 decode steps (rank 0, 1 req/s) all-reduce kernels take only
**4.0–4.7 %** of a step (`p7e-l-fp16tp2-profile-r1`), inside my 4–12 %. The reason is that vLLM does not use NCCL for
these small messages: its own one-stage peer-to-peer kernel (65 per forward, as counted in §4.1) reads the other GPU's
buffer directly over PCIe in **10–12 µs** per 8 KiB, 7–9× faster than NCCL's 89 µs through host memory. Meanwhile the
step is 80 % weight GEMMs reading 8.06 GB per GPU at ≈ 273 GB/s, the read roof: TP=2 halves the bytes each GPU must
read, which is exactly H1's lever. At TP=2's capacity an all-reduce carries ~46 tokens (46.5 streams by Little's law,
`p7b-l-fp16tp2-sweep`), ~370 KiB; at ~10 µs plus 370 KiB at the 3.6 GB/s this kernel reached on 1.77 MiB prefill
messages, 65 of them cost ≈ 7.5 ms (≈ 2.7 ms at PCIe Gen3 x16's nominal ~12 GB/s), i.e. **≈ 3–10 %** of the ≈ 83 ms
step at capacity **(prediction)**. Even 10 % cannot close a 2.8× gap.
**Why: INT4's per-stream cost was steep, as on LLM-S.** Little's law at each capacity point: TP=2 holds 46.5
concurrent streams at 0.68 ms added per stream; an INT4 replica holds 7.6 at 3.2–3.6 ms per stream. Part of the gap is
clock (the TP ranks ran at 850–960 MHz busy, the INT4 replica at ~600 MHz), but scaled to 600 MHz INT4-AWQ is still
≈ 3.3× steeper per stream. INT4 does make the 8B model fit one T4 at all (H5's "barely fits" half), with chrF++
−1.55 against FP16. Per GPU, LLM-L costs ~2.5× LLM-S for +4.6 chrF++ (47.52 vs 42.88; `p7b-l-fp16tp2-svc`,
`p6b-text-svc`).

### 4.8 Speech front-end and its placement (P6, P7)
**Expectation (H7).** Encoder 90–150 ms per clip whatever its length; LLM 55–75 % of GPU busy time at 3 req/s;
capacity 10–20 users, ASR-queue-bound.
**Change.** A gateway sends the audio to a Whisper server, then streams the LLM's translation (SLO: P95 TTFT_speech
≤ 1.5 s). Four arrangements: co-located on one T4 (time-sliced); plus ASR dynamic batching (up to 8); co-located under
CUDA MPS (spatial sharing); ASR on its own GPU.
**Measurement.** H7's arithmetic held: encoder 147.4 ms per clip at B = 1, flat in audio length (slope −0.01 ms per
second of audio over 795 calls), and all 6 451 Whisper calls had 3 000 mel frames (`p6b-asrbench`, `p6b-speech-svc`).
LLM decode is 88.5 % of per-request GPU time at zero load (LLM 2.61 s vs ASR 0.36 s per request) and 66.1–67.5 % of the
two processes' busy time at 3 req/s (`p6b-speech-svc`, `p6b-speech-profile`). **H7 confirmed on GPU time.** ASR WER
5.87 %, end-to-end chrF++ 41.20 (`p6b-speech-svc`).
But my capacity prediction was 6–10× too high. Co-located, capacity is **1.9 users** (0.1875 req/s), against 114 text
users on the same card (`p6b-speech-sweep-none`, `p6b-text-coloc-recheck`). The two processes time-slice the GPU, and
an ASR call that overlaps decode takes 818 ms P50 instead of 371 ms (2.2×, against my predicted 1.2–1.6×; pooled over
8 runs of `p6b-speech-sweep-none`). ASR batching did not move the SLO edge (capacity unresolved, < 0.25 req/s, mean
batch 1.02 there; `p6b-speech-sweep-dyn8`). Placement did: ASR on its own GPU serves **20 users**
(`p7d-speech-split-recheck`, bracket [20, 22.5)); co-located time-sliced **2.7**, under MPS **5.5**
(`p7c-speech-coloc-recheck`, `p7c-speech-coloc-mps-recheck`). The same-session split search gave ≥ 10 users, its
2.0 req/s point missing the SLO by 39 ms (`p7c-speech-split-sweep`), so 20 sits on an edge.

![F8](figures/F8_speech_stages.png)
*F8. Where the time to the first Hindi token goes, by measured load level (co-located on card `GPU-ad3468ad`: zero
load `p6b-speech-svc`, below and at capacity `p6b-speech-sweep-none`, overload `p6b-speech-lowload`, and ASR
dynamic(8) `p6b-speech-sweep-dyn8`). The overload run keeps its planned ID: it was planned as "low load" before
the capacity (0.1875 req/s) was known; offered 0.5 req/s, it achieved 0.418 req/s = 2.2× capacity, and result IDs
are never renamed.*

**Why.** On its own GPU the ASR stage is a plain queue with S ≈ 0.34–0.37 s. Before the split runs I predicted it
with M/D/1: at ρ = 0.6 (1.6 req/s) the mean wait is ρS ÷ 2(1 − ρ) ≈ 0.28 s and P95 TTFT_speech ≈ 0.85 + 0.46 + 0.05
≈ 1.35 s, inside 1.5 s; at ρ = 0.7 it is ≈ 1.7 s: **12–20 users** **(prediction)**, and 20 was measured. Co-located,
the ASR call is slowed by every LLM decode it overlaps, so the edge comes much earlier. Batching could not help at the
edge: at ρ_ASR ≈ 0.1 there is rarely a second request to batch, and the encoder is compute-bound anyway.
**Lesson:** co-located latency-sensitive processes interfere; placement fixed it.

## 5. Performance analysis

### 5.1 Measurement methodology
- **Open-loop load.** A separate client process sends each request at its scheduled Poisson time, whatever is in
  flight (a closed-loop client slows down with the server and hides the queue); a run whose P99 send lag exceeds
  10 ms is invalid. One client measures every backend through the same streaming API, on its own clock.
- **Protocol.** Saved seeded traces; warm-up excluded; ≥ 3 repeats per reported point (search probes 1); a fresh
  server for every run; ≥ 200 measured requests and ≥ 60 s of measured sends per GPU sweep point; telemetry at 10 Hz
  (SM clock, power, temperature, throttle reasons, memory); every run records its config, git commit, library and
  model versions and GPU UUIDs in `meta.json`.
- **Capacity search.** Double λ until the SLO fails, then bisect to ±10 %. A capacity is therefore the largest
  passing point on a discrete grid, and the next point tried failed 10–20 % higher; I give that bracket [pass, fail)
  wherever a ratio depends on it. The same grid point can recur: `p6b-text-coloc-recheck` and
  `p7a-fp16pc-chk-recheck` both give exactly 113.8 users for that reason.
- **Baseline capacity by trace replay.** A one-at-a-time server's queue follows exactly from arrival and service
  times (Lindley's recursion: each request starts at max(its arrival, the previous request's finish)), so I replayed
  the 265 measured service times through the arrival trace and validated the replay against real runs. *Disclosure:*
  the first, uncalibrated replay (capacity 0.25 users, `p3-baseline-replay`) failed its end-to-end check: predicted
  P95 TTFT 0.617 s against 0.887 s measured (`p3-baseline-validation/20261109T212127-0e2c0cc`). Requests that reach an
  idle GPU start at a low clock (585 MHz) and take +35 ms to the first token and ~2–4 % longer overall
  (`p3-baseline-lowload`). I wrote this mechanism down from the low-load runs (commit `020aab6`, 21:29 UTC) 8 minutes
  after the validation run had started, but before its first measured request and before any of its data was
  visible. The calibration was adopted only after the check failed: a request that arrives at an idle server gets the
  idle-start penalty, a request that queues keeps its warm service time, and the factors come from the low-load runs
  only. The calibrated check passes (−18.6 %, tolerance ±0.2 s), and three choices of inputs give 0.235–0.251 users:
  the card matters about as much as the calibration.
- **Output-length guard.** A configuration that loops to the 256-token cap would inflate tokens/s, so each one is
  checked against the baseline's mean n_out **69.0** and cap-hit **0 %** (limits > 2 points / > 10 %). None drifted:
  cap-hit 0–0.4 %, mean n_out 66.3–69.7 (Fq).
- **Quality** (chrF++, BLEU; WER for ASR) on the 265 test sentences for every configuration; LLM-L INT4 scores 45.97
  (`p7b-l-int4-1rep-svc`).

![Fq](figures/Fq_quality.png)
*Fq. Quality per configuration on the 265 test sentences (3 runs each), with output length and cap-hit rate against
the P3 reference (`p3-baseline-svc`).*

- **Analysis tools:** the roofline with roofs measured on the same card (§3); `torch.profiler` windows in separate
  runs, never in latency points, with HolisticTraceAnalysis (HTA) temporal and idle breakdowns; queueing theory
  (M/G/1, Little's law N = λ·W); and, for vLLM, a straight-line fit of TPOT against the number of concurrently
  decoding streams.

### 5.2 Pre-modification analysis: why the baseline is slow

**Prediction vs measurement** (`p3-baseline-svc`, `p3-roofs/20261109T184640-9bc91b5`):

| Quantity | Roofline arithmetic (§4.1) | Measured | Ratio |
|---|---|---|---|
| TPOT, batch 1 | ≥ 26.9 ms (copy roof) | 39.08 ms | **1.46×** |
| Prefill TTFT | 35–62 ms + request handling | 108.9 ms (P50) | 1.8–3.1× |
| Mean service time | ≈ 1.9 s at the roofline | 2.767 s | 1.46× |

**Roofline (H1).** Measured 39.1 ms = **1.46×** the 26.9 ms floor, inside H1's 1.5×. The profile shows why it is not
1.0×: the 197 GEMV kernels per token (7 projections × 28 layers + the output layer, exactly the model's weight
matrices) run at **245 GB/s**, at the roof; the rest is 1 400 small kernels launched one by one from Python, ~6 ms per
token in which the GPU waits for the host (`p3-baseline-profile`). The verdict depends on the roof: the GEMVs run
*above* the copy roof, and against the measured streaming-read roof (269.7 GB/s, 23.8 ms) HF is **1.64×**, outside
1.5×. I keep the copy-roof verdict I fixed in advance and report both.

**Queueing sets the capacity.** The replay gives **0.0243 req/s = 0.24 users** (`p3-baseline-replay`, calibrated
and validated), with the GPU busy only ρ = λ·E[S] ≈ 7 % of the time. M/G/1 arithmetic explains why:
- a Poisson arrival finds the server busy with probability ρ;
- a request that has to wait typically waits for the *remainder* of the job in front, whose mean is
  E[S²] ÷ 2E[S] = **1.56 s** for the measured service times, longer than the whole 1 s budget; 68 % of waiting
  requests wait more than 0.89 s;
- the SLO lets only 5 % of requests be late, so ρ can only be a few percent.

An infinite-stream M/G/1 fed with the 265 per-sentence service times (each the median of the three `p3-baseline-svc`
runs) gives 0.0258 req/s **(prediction)**, within 3 % of the uncalibrated replay's 0.0251 req/s, which uses the same
inputs. Two independent methods agree.

**Diagnosis.** Even perfect kernels (S at the 26.9 ms roofline per token) would leave a mean residual wait of
1.56 s × 26.9/39.1 ≈ 1.1 s **(prediction)**, still over budget. Halving S would only about double the capacity. No
kernel speed-up moves this much: **a new request must be able to join work that is already running**, and the GPU
must do several users' work per weight read. This is what pointed me to batching and then to continuous batching
(§4.2–4.3) rather than to kernel tuning. HTA agrees: the baseline GPU is idle 59 % of the profiled window (F6).

### 5.3 Post-modification performance
The one-card waterfall (F5) measured in session p7a:

| Step (card `GPU-3de20c73`) | Strict users [pass, fail) | Relaxed users | Tokens/s | Busy clock | Step gain (bracket range) |
|---|---|---|---|---|---|
| baseline (replay) | 0.238 [0.238, 0.240) | 1.35 (1.22–1.36)¹ | 9.3 (derived) | 953 MHz | |
| O1 dynamic(16) | < 0.5 (censored, P4, card `GPU-a0ffb577`) | 7.0 [7.0, 7.9) | 47.7 | 1021 MHz | relaxed ≈ 5.2× (5.1–6.5) |
| O2 vLLM FP16 | **35.2** [35.2, 39.1) | 35.2 | 233 | 567 MHz | relaxed ≈ 5.0× (4.5–5.6) |
| + prefix caching | **78.1** [78.1, 93.8) | 78.1 | 480 | 636 MHz | ≈ 2.2× (2.0–2.7) |
| + INT4-AWQ (with prefix) | 44.3 [44.3, 49.2) | 44.3 | 286 | 658 MHz | ≈ 0.57× (0.47–0.63) |
| + chunked prefill (FP16 + prefix) | **113.8** [113.8, 126.5) | 113.8 | 734 | 659 MHz | ≈ 1.46× over + prefix (1.21–1.62) |

*Brackets: [largest passing point, next point tried, which failed) from each experiment's `sweep.json`; vLLM relaxed
brackets equal the strict ones. A step gain is the ratio of largest passing points; its range takes the two brackets'
extremes. ¹ The baseline's relaxed range is over the replay's calibration choices (`p7a-baseline-replay`); F5's
"×5.1–5.7" label for O1 uses that range alone, the table's 5.1–6.5 adds O1's bracket.*

Why the busy clock differs between rows: the batch-1 baseline and O1 hardly use the tensor cores, so the 70 W cap
lets the card run near 1 000 MHz; vLLM's batched GEMMs draw more power per cycle and the cap pulls the clock to
567–659 MHz. The baseline is bound by memory bandwidth, whose clock the power cap does not move, so it does not gain
from a faster SM clock; vLLM's capacity does (0.062 users per MHz for FP16, 0.173 for the best configuration on this
card, against my predicted 0.057 and 0.168; `p7a-fp16-recheck`, `p7a-fp16pc-chk-recheck`).

![F2](figures/F2_latency_kaggle_meta-llama-llama-3-2-3b-instruct_p7.png)
*F2. P95 TTFT and TPOT vs offered load, LLM-S, P7 sessions (`p7a-*-recheck`, `p7b-s-best-*-sweep`, replay
`p7a-baseline-replay`). Strict and relaxed SLO lines drawn; every vLLM curve crosses the TPOT line first.*

![F3](figures/F3_capacity_kaggle_meta-llama-llama-3-2-3b-instruct.png)
*F3. Capacity per configuration, strict and relaxed, every session, each row with its card and busy clock.*

**What sets a vLLM capacity: the per-stream slope.** Fitting TPOT against the number of concurrently decoding
streams N gives a straight line per configuration (every run of `p5b-fp16-sweep-*`, `p5b-fp16pc-sweep-*`,
`p5b-int4pc-sweep-*`, `p5b-fp16pc-chk-sweep-*`; 16–22 runs each, card `GPU-6326f303`):

| Configuration | TPOT fit (ms) | Slope: cost of one more stream |
|---|---|---|
| vLLM FP16 | 27.0 + 2.09·N | 2.09 ms |
| + prefix caching | 27.8 + 1.26·N | 1.26 ms |
| + INT4-AWQ | 9.9 + 2.26·N | 2.26 ms |
| + chunked prefill | 23.4 + 1.01·N | 1.01 ms |

These are local fits over N ≈ 5–102, so I compare only the slopes. The intercepts are extrapolations: close to the
27.6 ms roofline for FP16 (27.0 ms) and + prefix (27.8 ms), but not for chunked (23.4 ms, below the roof, which no
real step can be) or INT4 (9.9 ms against a measured batch-1 step of 17.3 ms, `p5b-int4pc-svc`). The **slope** is the
price of one more user, paid by every user, and it decides where the 100 ms line is crossed. Little's law closes the
loop: the number of streams in flight is N ≈ λ · n_out · TPOT, so a higher TPOT means more concurrent streams, which
raises TPOT again; TPOT therefore climbs faster than linearly near the bound. This one model explains all four vLLM
rows: prefix caching and chunked prefill flatten the slope, INT4 steepens it.

**Roofline after the change (H1).** Same-card batch-1 TPOT 29.0 ms (vLLM) vs 40.1 ms (HF): vLLM is **1.05×** the
copy-roof roofline of 27.6 ms (one-step ITL 28.5 ms: 1.03×), or 1.21× against the read roof's 24.0 ms
(`p5b-fp16pc-svc`, `p5b-hf-svc`, `p5b-roofs`). At batch 1 there is almost nothing left to gain.

**Where the GPU's time goes (F6).** Across the profiled runs the GPU's idle share falls from 59 % (baseline) to 22 %
(best). What remains is almost all host wait: vLLM V0 replays CUDA graphs only for decode-only steps, so at 16 req/s,
where nearly every step is mixed, idle rises again to 27–35 %, 97–98 % of it waiting for the CPU
(`p5c-fp16pc-chk-profile-r16`). In the busy part, weight GEMMs take 80–86 % of forward GPU time
(`p5c-fp16pc-profile`, `p5c-fp16pc-chk-profile`). The next bottleneck is the CPU-side scheduler, not the GPU.

![F6](figures/F6_hta_temporal.png)
*F6. HTA temporal breakdown of the profiled windows (median of 3 runs each; rows at their own offered rate and card).
Profiling inflates host time, so these are shares, not latencies (`p3-baseline-profile`, `p4-o1-dyn16-profile`,
`p5b-fp16pc-profile`, `p5b-int4pc-profile`, `p5c-fp16pc-chk-profile`).*

**Communication on two GPUs (H6).** Covered with the measurements in §4.7: α ≈ 85 µs and β ≈ 4 GB/s for NCCL, but
vLLM's peer-to-peer kernel keeps the 65 all-reduces per forward to 4.0–4.7 % of a TP=2 decode step at 1 req/s
(`p7e-l-fp16tp2-profile-r1`), ≈ 3–10 % at capacity **(prediction)**.

### 5.4 The roofline, phase by phase
To see every phase on the same scale, I placed each phase's measured work on a roofline drawn with the roofs of the
card it ran on (R3–R7b). P1 and P2 ran only on the laptop with the dev model, and P8 had no runs, so they have no
roofline. Every point is **(arithmetic)** from measured inputs:
- **x, arithmetic intensity** = FLOPs ÷ bytes moved from DRAM per step. FLOPs = 2 × parameters per token; bytes =
  the weights (as the server reported them) + the KV cache read at the average decode position (mean prompt + half
  the mean output).
- **y, achieved TFLOP/s** = those FLOPs ÷ the measured time: the P50 TPOT at batch 1, the P50 TTFT for prefill, or
  the median batch step in the P4 benchmark.
- **At capacity**, the number of concurrently decoding streams comes from Little's law: streams = output tokens/s ×
  P50 TPOT. The decode step then does 2N × streams FLOPs, and the achieved rate is 2N × output tokens/s. Prefill FLOPs
  are left out, so these points slightly understate the work done.
- **Labels** give each point's share of the attainable roof at its intensity, min(intensity × copy bandwidth, burst
  FP16). Right of the ridge they also give the share of the large-matmul rate (8192³, short test), a more realistic
  ceiling under the power cap. The P7 charts also draw the 60 s sustained test; P3–P6 cards had none.

| Phase (card) | Point | Intensity (FLOP/B) | Achieved TFLOP/s | Share of roof |
|---|---|---|---|---|
| P3 (`GPU-32471e19`) | HF decode, batch 1 | 1.0 | 0.16 | 69 % |
| | HF prefill (zero-load TTFT) | 234 | 13.9 | 33 % (57 % of large-matmul) |
| P4 (`GPU-0c2ab7e1`) | HF decode step, B = 1 → 64 | 1.0 → 48 | 0.18 → 2.09 | 77 % → 18 % |
| | O1 dynamic(16) at relaxed capacity (another card) | 1.7 | 0.27 | 65 % |
| P5 (`GPU-6326f303`) | HF / vLLM FP16 / vLLM INT4 decode, batch 1 | 1.0 / 1.0 / 2.8 | 0.16 / 0.22 / 0.37 | 68 / 95 / 57 % |
| | vLLM FP16 / + prefix / + INT4 / + chunked at capacity | 21 / 37 / 56 / 50 | 2.0 / 3.6 / 2.6 / 5.1 | 41 / 42 / 20 / 43 % |
| P6 (`GPU-ad3468ad`) | Whisper encoder, B = 1 / 8 | 1 793 / 14 344 (upper bounds) | 15.3 / 13.8 | 75 / 67 % of large-matmul |
| | LLM best configuration at text capacity | 49 | 4.75 | 41 % |
| P7a (`GPU-3de20c73`) | baseline decode → O1 → O2 → + prefix → + INT4 → + chunked | 1.0 → 2.0 → 17 → 34 → 33 → 48 | 0.16 → 0.31 → 1.50 → 3.09 → 1.84 → 4.72 | 70 → 65 → 38 → 38 → 24 → 42 % |
| P7b (`GPU-9ece4097`) | LLM-L TP=2 per GPU: batch 1 / at capacity | 1.0 / 42 | 0.16 / 4.45 | 67 / 46 % |
| | LLM-L INT4 replica: batch 1 / at capacity | 2.8 / 19 | 0.35 / 1.64 | 53 / 36 % |

Sources: `p3-baseline-svc`; `p4-batchbench/20261110T065224-7af9183`, `p4-o1-dyn16-sweep`; `p5b-hf-svc`,
`p5b-fp16pc-svc`, `p5b-int4pc-svc`, `p5b-fp16-sweep-strict`, `p5b-fp16pc-sweep-strict`, `p5b-int4pc-sweep-strict`,
`p5b-fp16pc-chk-sweep-strict`; `p6b-asrbench/20261112T055625-97e1f31`, `p6b-text-coloc-recheck`; `p7a-baseline-svc`,
`p7a-o1-dyn16-recheck`, `p7a-*-recheck`; `p7b-l-fp16tp2-svc`, `p7b-l-fp16tp2-sweep`, `p7b-l-int4-1rep-svc`,
`p7b-l-int4-1rep-sweep`; roofs from the same card's `p3-roofs`, `p4-roofs`, `p5b-roofs`, `p6b-roofs`, `p7a-roofs`,
`p7b-roofs`.

![R3](figures/R_roofline_p3.png)
*R3. P3 baseline. Batch-1 decode sits at an intensity of ~1 FLOP/byte, 178× left of the ridge, at 69 % of the copy
roof: the GPU is waiting on memory and on Python launches, never on arithmetic. Prefill sits right of the ridge, as
§4.1 worked out, but reaches only a third of the burst roof because TTFT also includes request handling.*

**P3: the baseline is a memory-bound point that cannot move.** One request at a time means intensity ≈ 1 forever:
each token re-reads all 6.4 GB of weights to do 6.4 GFLOP. The only way up a memory-bound roofline is to the
*right*, by doing more FLOPs per byte, and that needs several requests to share a weight read.

![R4](figures/R_roofline_p4.png)
*R4. P4 request batching. The batch benchmark walks the decode point to the right (B = 1 → 64, intensity 1 → 48) and
achieved TFLOP/s rises 12×, but the points fall away from the roof (77 % → 18 %) because eager attention copies the KV
cache every step. Under real load the O1 server had only ~1.7 streams in flight by Little's law (hollow: P4's sweep
ran on another card), so in service it barely left the batch-1 corner.*

**P4: batching moves the point right, but my implementation fell away from the roof.** The roofline explains both
halves of the O1 result. The offline benchmark shows the hardware lever works: from B = 1 to 32 intensity rose
27× and tokens/s 9.87×. But each step's time grew far faster than its bytes (the KV-copy path, §4.2), so efficiency collapsed as B
grew. And under the open-loop load at the relaxed capacity only ~1.7 streams were in flight on average, because
requests rarely overlapped: intensity 1.7, almost the baseline's point.

![R5](figures/R_roofline_p5.png)
*R5. P5 vLLM on one card. At batch 1, vLLM's CUDA graphs take decode from 68 % to 95 % of the roof at the same
intensity. Under load at capacity, continuous batching moves every configuration 20–56× to the right; the chunked
configuration does 5.1 TFLOP/s, 23× the batch-1 rate. INT4 has the highest intensity (fewest weight bytes) but the
lowest efficiency (20 %): its real work, dequantising weights, is not in the 2N FLOP count.*

**P5: continuous batching finally moves the operating point.** This is the picture of where the 478× came from. Every
vLLM configuration at capacity sits 20–56× right of the baseline's point and runs 2.0–5.1 TFLOP/s instead of 0.16. Yet
all of them are still *left of the ridge* (179 FLOP/byte on this card): even at 180 users the decode step is memory-bound in
roofline terms, and the step time is set by the 100 ms TPOT bound before it reaches the compute roof. Part of the
~57 % gap below the roof is what F6 measured, the GPU idle while it waits for the CPU scheduler; the rest is prefill
work not counted here and kernels that run below the bandwidth roof. INT4 illustrates H5's refutation in one glance: fewer bytes push its point right, but it
falls furthest below the roof because the AWQ kernel on sm75 spends its time unpacking weights, which the 2N FLOP
count does not see.

![R6](figures/R_roofline_p6.png)
*R6. P6 speech. The Whisper encoder sits two orders of magnitude right of the ridge (an upper bound: activations are
not counted) and runs at 75 % of this card's large-matmul rate at B = 1, 67 % at B = 8 (P6 cards had no 60 s test): compute-bound, so
batching cannot make it cheaper per clip. The LLM at text capacity on the same card is memory-side at 41 %.*

**P6: two very different workloads share one GPU.** The encoder is the only compute-bound work in the whole project,
and it is already near the power-capped ceiling, which is why ASR batching did not help (§4.8). The LLM decode on the
same card is memory-side. When the two time-slice, the encoder's compute and the LLM's bandwidth do not overlap: one
waits while the other runs, consistent with the 2.2× ASR slowdown I measured.

![R7a](figures/R_roofline_p7a.png)
*R7a. P7 one-card waterfall (the F5 card). Each step of the waterfall is a point: baseline (1.0 FLOP/byte) → O1 (2.0)
→ vLLM (17) → + prefix caching (34) → + chunked prefill (48), with achieved TFLOP/s rising 0.16 → 4.72. INT4 again
moves left and down from + prefix caching.*

**P7a: the waterfall drawn on the roofline.** The one-card session repeats P5's picture on a single card, so the
steps compare directly. Prefix caching and chunked prefill do not change the arithmetic of a decode step; they move
the point right by letting more streams share each step (18 → 41 → 62 streams), which is the per-stream slope of
§5.3 seen from the hardware side.

![R7b](figures/R_roofline_p7b.png)
*R7b. P7 two GPUs, LLM-L, per GPU. TP=2 at capacity reaches intensity 42 and 4.45 TFLOP/s per GPU (46 % of the roof);
an INT4 replica at capacity reaches only 19 and 1.64 TFLOP/s (36 %). At batch 1, TP=2 halves each GPU's weight bytes,
so both GPUs sit near the bandwidth roof (67 %) at intensity 1.0.*

**P7b: why TP=2 beat the INT4 replicas.** Per GPU, TP=2 holds 46 streams at capacity and an INT4 replica 7, so TP=2's
point is much further right and higher. The INT4 replica, like INT4 on LLM-S, falls further below its roof. Even with
the communication cost of §4.7, splitting the weights kept each GPU in the efficient part of the memory-bound regime.

**What the six charts say together.** No LLM decode configuration in this project came near the compute roof.
The improvements came from moving right along the bandwidth slope, from one request per weight read (intensity 1) to
~60 streams per weight read (intensity ~50), not from making any kernel faster. The baseline's problem was never the
hardware's speed but its intensity, and the fix was scheduling.

## 6. Results and observations

### 6.1 Improvements observed

| What | Before | After | Change | Source |
|---|---|---|---|---|
| Strict capacity, LLM-S, one T4 | 0.238 users | **113.8 users** | **478×** (473–532×) | `p7a-baseline-replay`, `p7a-fp16pc-chk-recheck` |
| Relaxed capacity, same card | 1.35 users | 113.8 users | ≈ 84× (derived) | same |
| Output tokens/s at relaxed capacity | 9.3 | 734 | ≈ 79× (derived) | §5.3 table |
| Batch-1 TPOT, same card | 40.1 ms (HF) | 29.0 ms (vLLM) | 1.38×; 1.05× of roofline | `p5b-hf-svc`, `p5b-fp16pc-svc` |
| GPU idle share (profiled windows) | 59 % | 22 % | | F6 |
| Quality, chrF++ | 42.92 | 42.88 | unchanged | `p3-baseline-svc`, `p6b-text-svc` |
| LLM-L (8B) | does not fit one T4 in FP16 | 90 users on 2 T4s (TP=2) | | `p7b-l-fp16tp2-sweep` |
| Speech (ASR + LLM) | 2.7 users co-located | 20 users, ASR on its own GPU | ≈ 7.4× across sessions, ≥ 3.7× within one | `p7c-speech-coloc-recheck`, `p7d-speech-split-recheck` |

### 6.2 Hypotheses

| H | Statement (short) | Verdict | Key evidence |
|---|---|---|---|
| H1 | batch-1 decode within 1.5× of weights ÷ bandwidth | **Confirmed** on the copy roof | HF 1.46× (1.64× on the read roof; `p3-baseline-svc`); vLLM TPOT 1.05× (1.21×; `p5b-fp16pc-svc`); TP=2 GEMMs at the read roof (`p7e-l-fp16tp2-profile-r1`) |
| H2 | ≥ 10× tokens/s from B = 1 to 32 | **Refuted, narrowly** (9.87×) | KV-copy attention path, +1.7–2.5 ms per sequence (`p4-batchbench`) |
| H3 | continuous batching beats my request batching | **Confirmed** | strict < 0.5 users (P4, card `GPU-a0ffb577`, `p4-o1-dyn16-censored`) → 35.2 users (p7a card, `p7a-fp16-recheck`) |
| H4 | prefix caching lowers P50 TTFT under load | **Confirmed** | 141 → 69 ms at 4 req/s; capacity ≈ 2.2× (2.0–2.7) (`p5b-fp16pc-sweep-strict`, `p7a-fp16pc-recheck`) |
| H5 | INT4 is a memory lever, helps LLM-L more; batch 1 may not improve | **Memory: confirmed. LLM-S capacity: refuted (≈ 0.57×). Batch-1 caveat: refuted (1.7× faster). LLM-L: fits one GPU, but loses to TP=2** | `p5b-int4pc-svc`, `p7a-int4pc-recheck`, `p7b-l-int4-1rep-sweep` |
| H6 | two INT4 replicas beat FP16 TP=2 for LLM-L | **Refuted** (32 vs 90 users); comm 4.0–4.7 % at 1 req/s (≈ 3–10 % at capacity, prediction) | `p7b-l-*-sweep`, `p7e-l-fp16tp2-profile-r1` |
| H7 | in speech mode LLM decode dominates GPU time; fixed 30 s window | **Confirmed** (88.5 %; 3 000 frames always); latency set by time-slicing | `p6b-speech-svc`, `p6b-asrbench`, `p7c-speech-coloc-recheck` |

Three of my seven hypotheses (H2, H5, H6) were wrong at least in part, and so was my chunked-prefill guess. Those
taught me the most, because each one forced me to find the mechanism I had missed.

### 6.3 Scorecard: every numeric prediction against the measurement

Rows marked † were computed in the same session as the measurement they are scored against and committed after it
(the P3/P4 roofline arithmetic of §4, whose thresholds 1.5× and ≥ 10× were fixed in advance, and the M/G/1 capacity,
first committed 21 minutes after the replay result). Every other row was committed before the session that measured
it.

| Prediction or calculation (§4.1) | Predicted / computed | Measured | Verdict |
|---|---|---|---|
| H1 batch-1 TPOT † | ≥ 26.9 ms, ≤ 1.5× of it | 39.1 ms (1.46×) | ✓ |
| Prefill TTFT (compute-bound) † | 35–62 ms + handling | 108.9 ms | ✗ (overheads larger) |
| Baseline service time at roofline † | ≈ 1.9 s | 2.77 s (1.46×) | ✓ ratio as H1 |
| Baseline capacity, M/G/1 † | 0.0258 req/s | 0.0251 (uncalibrated replay) | ✓ within 3 % |
| H2 tokens/s, B = 1 → 32 † | bar ≥ 10× (in advance); ~28× at the roofline | 9.87× | ✗ |
| O1 relaxed capacity (simulator, refitted) | dynamic 6.59 / static 3.42 users (6.0 / 3.0 on the search grid) | 6.0 / 3.0 | ✓ |
| O1 strict capacity | censored, < 0.5 users | censored, < 0.5 | ✓ |
| vLLM FP16 strict capacity | 55–70 users | 50 (P5 card), 35.2 (headline card) | ✗ (high) |
| vLLM batch-1 TPOT | 29–33 ms | 29.0 ms | ✓ |
| Prefix-cache hit rate | 0.80–0.86 | 0.839–0.841 | ✓ |
| P50 TTFT at 4 req/s, without / with cache | 0.10–0.20 / 0.04–0.08 s | 0.141 / 0.069 s | ✓ |
| Chunked prefill gain | ±10 % | +46 % (headline card), +80 % (P5) | ✗ |
| INT4 weights / KV gain | ≈ 2.1 GiB / 1.7–1.8× | 2.14 GiB / 1.66× | ✓ / ✗ narrowly |
| INT4 batch-1 TPOT | 14–22 ms | 17.3 ms | ✓ |
| INT4 capacity vs FP16 + prefix | unchanged, then +10–50 % | ≈ 0.57× | ✗ (wrong sign) |
| All-reduce, 8 KiB / 64 MiB | 15–40 µs / 3–8 GB/s | 88.9 µs / 4.0 GB/s | ✗ / ✓ |
| TP=2 vs two INT4 replicas (H6, revised) | TP=2 2–5× | 2.8× | ✓ |
| TP=2 comm share at 1 req/s | 4–12 % | 4.0–4.7 % | ✓ |
| INT4 replica scaling efficiency | 0.85–1.0 | 1.00 | ✓ |
| Whisper encoder per clip | 90–150 ms, flat in length | 147.4 ms, flat | ✓ |
| LLM share of GPU busy time, speech | 55–75 % | 66.1–67.5 % | ✓ |
| Co-located ASR slowdown | 1.2–1.6× | 2.2× | ✗ |
| Speech capacity, co-located batch 1 | 10–20 users | 1.9 users | ✗ (6–10× too high) |
| Speech capacity, ASR on its own GPU | 12–20 users | 20 users | ✓ |
| Headline ratio on the p7a card | ≈ 461× | 478× | ✓ |

The pattern in the misses is the most useful thing in this table. Everything I worked out from **bytes moved** at
batch 1 came out right: H1, and the blind predictions for vLLM batch-1, INT4 batch-1 and the encoder time. What I got wrong was **interaction under load**:
how the step grows with each extra stream (vLLM FP16, INT4 capacity), how many separate weight reads the GPU must do
(chunked prefill), and how two processes share one GPU (speech). Roofline arithmetic tells you the floor; queueing and
scheduling decide how far above it a loaded system runs.

### 6.4 Key findings
1. **Batch-1 decode is memory-bound and near its roofline** (1.46× in HF, 1.05× in vLLM): kernels were not the problem.
2. **Interactive capacity was set by queueing**: the baseline missed its SLO with the GPU ~93 % idle.
3. **Scheduling granularity mattered most**: request-level batching raised throughput only; step-level batching took
   strict capacity from < 0.5 to 35 users.
4. **In vLLM the per-user TPOT slope sets capacity**; prefix caching and chunked prefill won by removing standalone
   prefill passes, i.e. extra weight reads. **INT4 on a T4 trades bytes for compute** and lost under load.
5. **TP=2 over PCIe was cheap for decode** (tiny all-reduces through a peer-to-peer kernel), and **co-located
   processes interfere by time-slicing**, which placement fixed and batching could not.

### 6.5 Challenges and threats to validity
1. **Card variance.** Busy clocks differed up to ~2× between cards at the same power; the best LLM-S configuration
   served 180 / 90 / 114 users on three cards (`p5b-fp16pc-chk-sweep-strict`, `p6a-fp16pc-chk-recheck`,
   `p6b-text-coloc-recheck`), ≈ 0.17 users per MHz (an observation over a few cards, not a model; P5's 180 also used
   shorter windows). I added a 60 s sustained test on every GPU and re-measured the whole waterfall on one card (p7a).
2. **Too-short windows.** P5's sweep points measured only 12–45 s; re-checked with ≥ 60 s windows (p6a), every
   capacity came out at about half (Appendix C), and the one-card p7a values replace them. P5's session-1 F3 row with
   relaxed (35) below strict (40) is an artefact of those windows and is not used.
3. **Replay-derived baseline.** Its calibration came after the first validation failed (§5.1), and P7 reuses P3/P4's
   factors without a new validation run. At 0.238 users only 14 of 20 trace seeds meet the SLO (P95 TTFT across
   seeds 0.20 / 0.58 / 1.30 s at p10 / p50 / p90; `p7a-baseline-replay`, `capacity.spread`): with one request every
   ~42 s a trace holds few queueing episodes, so the baseline is uncertain by far more than its search bracket.
4. **Cross-session comparisons.** O1's strict value in F5 comes from P4 (another card). The speech split/co-located
   ratio is 7.4× across sessions but **≥ 3.7×** within one (p7c), with a 1 req/s anchor agreeing.
5. **Measuring the measurer.** The client changed from httpx (P2–P4) to aiohttp; an A/B on the M1 found 1.7–5.6 ms
   lower TTFT, and no capacity or verdict lies within that gap of an SLO bound (`p6-ab-httpx`, `p6-ab-aiohttp`). At
   ≥ 200 users my client's send lag exceeded 10 ms, so the LLM-S two-replica capacity is a one-probe lower bound.
6. **Profiling.** Profiled runs inflate host time (used for kernel shares and idle causes only); rank 1 of TP=2 never
   wrote a trace, so the comm share is rank 0 at 1 req/s and the share at capacity is a prediction. Profiler traces
   are too large to commit; the HTA summaries derived from them are committed with each run.
7. **Budget.** ≈ 56 GPU-h (0.58 + 4.35 + 6.4 + 9.35 + 10.4 + 25.4 for P2–P7; P6 and P7 over budget), hence the
   replay baseline and single search probes; partly estimated from batch logs, still to be confirmed on the quota page.
8. **The protocol itself** was amended seven times, each after a measurement exposed a weakness (Appendix B); e.g. a
   220-request trace from 265 sentences repeated ~32 % of the prompts, which a prefix cache would have reused whole.

## 7. Conclusion

**Outcomes.** On one 70 W T4 the service went from a quarter of an interactive user to 113.8 users (478×) with
unchanged quality, through continuous batching, prefix caching and chunked prefill. My own batching helped throughput
only and INT4 cut capacity to ≈ 0.57×. On two GPUs tensor parallelism beat INT4 replicas 2.8×; for speech, ASR
placement mattered more than batching.

**What I learned.**
- *Measure the roof before optimising.* A short bandwidth test showed that batch-1 decode was already near its floor,
  which kept me from tuning kernels that could not matter.
- *Latency is mostly waiting.* M/G/1 and Little's law predicted the baseline capacity from service times alone and
  showed why a request must be able to join running work.
- *Find the binding resource.* INT4 freed memory that was never short; chunked prefill removed weight reads I had not
  counted. Each refuted prediction pointed at the resource that mattered.
- *Write the arithmetic down first.* In P3 and P4 I did the roofline arithmetic alongside the measurements; from P4's
  batching on I committed numbers before each session instead, which made every miss visible and forced me to
  explain it; the scorecard (§6.3) shows my byte-counting was reliable and my intuition about loaded systems was not.
- *Benchmarking is an experiment.* Open-loop load, repeats, long windows and one card per ratio mattered as much as
  the optimisations: without them several early numbers were off by about 2×.

**Next steps.** A newer GPU (sm80+, with Marlin INT4 and FlashAttention-2) to test whether INT4 then helps under load;
vLLM's V1 engine, which targets the CPU scheduling overhead that F6 shows as the remaining idle time; a faster load
generator to resolve the ≥ 200-user point; and a two-rank TP=2 profile at capacity to replace my 3–10 % prediction.

### 7.1 Reproduction guide
Every number in this report can be traced and rebuilt at four levels, from cheapest to most expensive.
1. **Clean clone → environment** (M1 or any Python 3.11 machine with `uv`, a few minutes): clone the repository, then
   `make setup` (creates `.venv` with the pinned dependencies) and `make check` (lint, the default test suite on a
   fake backend that needs no model, and an integrity check). No GPU, weights or dataset are needed.
2. **Figures from the committed results** (no GPU, ~15 s): `make figures` rebuilds every figure from `results/` only
   and writes an index of which experiments each figure drew. From a fresh clone on 15 Nov, 36 of 36 regenerated
   figure files were byte-identical to the committed ones.
3. **This report** (no GPU): `make report` builds the HTML with figures embedded, prints the PDF with headless Chrome
   if installed, and runs a citation check: every run and experiment ID cited here must exist under `results/` and in
   `results/runs_index.csv`, or the build fails. The derived numbers of each phase can be recomputed from `results/`
   by its evidence script (the P3 and P4 ones first need `make workload`, which downloads the FLEURS text and the
   tokenizers).
4. **Re-running an experiment on a GPU** (Kaggle T4): every experiment is a YAML file under
   `configs/experiments/<phase>/` with its traces committed under `results/traces/`, and every Kaggle session was a
   batch file under `platforms/kaggle/batches/`. Run `make kaggle-bundle` and upload the bundle as a private Kaggle
   dataset; on a "GPU T4 x2" notebook with Internet on and a Hugging Face token in Kaggle Secrets (the Llama models are
   gated), run the batch, which writes the results and profiler traces to `/kaggle/working`; back on the laptop,
   `make kaggle-merge ZIP=<batch>.zip` adds the new runs (it never overwrites), then `llmserve analyze <exp_id>`,
   `make figures` and `make report`.

**Expect different absolute numbers** on another T4: compare through the same-session ratios (F5) and the sustained
clock that `llmserve roofs --sustained` records, not through absolute users.

## 8. References

1. W. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023 (vLLM).
2. G.-I. Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative Models", OSDI 2022.
3. A. Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve", OSDI 2024 (chunked prefill).
4. J. Lin et al., "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration", MLSys 2024.
5. M. Shoeybi et al., "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism", 2019.
6. S. Williams, A. Waterman, D. Patterson, "Roofline: An Insightful Visual Performance Model", CACM 52(4), 2009.
7. L. Kleinrock, *Queueing Systems, Vol. 1: Theory*, Wiley, 1975 (M/G/1, Pollaczek–Khinchine); J. D. C. Little,
   "A Proof for the Queuing Formula L = λW", Operations Research 9(3), 1961.
8. A. Conneau et al., "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech", IEEE SLT 2022.
9. A. Radford et al., "Robust Speech Recognition via Large-Scale Weak Supervision", ICML 2023 (Whisper).
10. A. Grattafiori et al., "The Llama 3 Herd of Models", 2024.
11. M. Popović, "chrF++: words helping character n-grams", WMT 2017; M. Post, "A Call for Clarity in Reporting BLEU
    Scores", WMT 2018 (sacreBLEU).
12. Meta, HolisticTraceAnalysis (HTA), 0.5.0; PyTorch profiler.
13. NVIDIA, "NVIDIA T4 Tensor Core GPU" datasheet (specifications in §3).

<!-- appendix -->

# Appendix

## A. Results index for the headline numbers

Every run is listed in `results/runs_index.csv`; each experiment directory holds its runs' `meta.json`,
`summary.json`, `requests.jsonl`, `gpu.csv` and `quality.json`.

| Number in the report | Source |
|---|---|
| baseline 0.238 / 1.35 users (one card) | `p7a-baseline-replay` (service times `p7a-baseline-svc`) |
| baseline 0.24 users (P3, validated); uncalibrated 0.25 users | `p3-baseline-replay`; validation `p3-baseline-validation/20261109T212127-0e2c0cc`; low load `p3-baseline-lowload` |
| baseline relaxed 1.36 users (P4) | `p4-baseline-replay`; check run `p4-baseline-validation-relaxed/20261110T065841-7af9183` |
| TPOT 39.1 ms, service 2.77 s, n_out 69.0, chrF++ 42.92, 3 212 749 824 params | `p3-baseline-svc/20261109T184653-9bc91b5`, `…T190025…`, `…T191357…` |
| roofs 239.2 / 269.7 GB/s (P3 card) | `p3-roofs/20261109T184640-9bc91b5` |
| roofs 235.4 GB/s, 21.4 TFLOP/s large-matmul rate (P4 card, inputs to §4.1) | `p4-roofs/20261110T064938-7af9183` |
| headline-card roofs: copy 232.6 / read 269.7 GB/s, burst 43.3 TFLOP/s, sustained 30.3 → 28.4 TFLOP/s, 585 → 525 MHz, 70 → 77 °C, ridge 186 FLOP/byte | `p7a-roofs/20261112T191616-8b850d0` (start), `p7a-roofs/20261112T231007-8b850d0` (end), `roofs.json → memory, matmul, sustained` |
| host x86-64, 31.35 GB RAM, driver 580.178.04 | `p7a-fp16pc-chk-recheck/20261112T205223-8b850d0` (`meta.json → hardware`) |
| GEMV 245 GB/s, 197 GEMVs + 1 400 small kernels, host wait | `p3-baseline-profile` |
| per-phase rooflines R3–R7b (intensity, achieved TFLOP/s, share of roof) | runs listed under the §5.4 table; values in `report/figures/index.json → roofline_phases` |
| H2 9.87×, step and roofline table, F1 | `p4-batchbench/20261110T065224-7af9183` |
| O1 6.0 users relaxed, censored strict; static 3.0; waste 1.5–11 % / 30–31 % | `p4-o1-dyn16-sweep`, `p4-o1-dyn16-censored`, `p4-o1-static16-sweep`, `p4-o1-static16-censored`, `p4-batchbench` |
| one-card waterfall (F5) | `p7a-fp16-recheck`, `p7a-fp16pc-recheck`, `p7a-int4pc-recheck`, `p7a-fp16pc-chk-recheck`, `p7a-o1-dyn16-recheck`, `p7a-roofs` |
| capacity brackets, step-gain and 473–532× ranges | `sweep.json → bracket_users` of `p7a-fp16-recheck`, `p7a-fp16pc-recheck`, `p7a-int4pc-recheck`, `p7a-fp16pc-chk-recheck`, `p7a-o1-dyn16-recheck`; `p7a-baseline-replay` (`replay.json → tiers.strict.capacity.bracket_rps`) |
| derived ratios ≈ 84× (relaxed), ≈ 79× (tokens/s), 1.38× (batch-1 TPOT), ≈ 7.4× (speech), users per MHz | arithmetic on the cited values in §5.3 and §6.1 |
| baseline seed spread: 14 of 20 seeds, P95 TTFT 0.20 / 0.58 / 1.30 s | `p7a-baseline-replay` (`replay.json → tiers.strict.capacity.spread`) |
| read roof 269.7 GB/s (HF 1.64×); vLLM 1.05× / 1.21× | `p3-roofs/20261109T184640-9bc91b5`; `p5b-roofs`, `p5b-fp16pc-svc` |
| vLLM FP16 50 users (P5 card); KV 3 428 / 5 698 pages | `p5b-fp16-sweep-strict`; `p5b-fp16pc-svc`, `p5b-int4pc-svc` |
| comm share at capacity ≈ 3–10 % (prediction) | inputs: 46.5 streams, TPOT P50 83.1 ms `p7b-l-fp16tp2-sweep`; custom-kernel 3.6 GB/s `p7e-l-fp16tp2-profile-r1` |
| balancer hop +2.3 ms P50 TTFT | `p7-lb-direct`, `p7-lb-1rep` (M1) |
| speech split first search ≥ 10 users | `p7c-speech-split-sweep` |
| ASR dynamic(8) unresolved < 0.25 req/s, mean batch 1.02 | `p6b-speech-sweep-dyn8` |
| encoder 147.4 ms, flat in audio length | `p6b-asrbench` |
| LLM share 88.5 % (zero load), 66.1–67.5 % (3 req/s) | `p6b-speech-svc`, `p6b-speech-profile` |
| per-stream slopes (every sweep run), KV usage, INT4 memory | `p5b-fp16-sweep-strict`, `p5b-fp16-sweep-relaxed`, `p5b-fp16pc-sweep-strict`, `p5b-fp16pc-sweep-relaxed`, `p5b-int4pc-sweep-strict`, `p5b-int4pc-sweep-relaxed`, `p5b-fp16pc-chk-sweep-strict`, `p5b-fp16pc-chk-sweep-relaxed`, `p5b-fp16pc-svc`, `p5b-int4pc-svc` |
| M/G/1 0.0258 req/s (prediction from measured service times) | `p3-baseline-replay` inputs: per-sample median S over the three runs `p3-baseline-svc/20261109T184653-9bc91b5`, `…T190025…`, `…T191357…` |
| residual wait ~1.1 s at the roofline (prediction) | 1.56 s × 26.9 / 39.1 ms, from `p3-baseline-svc` and `p3-roofs` |
| O1 quality: ±0.2 chrF++, 5–6 % of outputs differ | `p4-o1-dyn16-sweep`, `p4-o1-static16-sweep` vs `p3-baseline-svc/20261109T184653-9bc91b5` |
| prefill stall 37 ms, mixed steps, GEMM share 80–86 % | `p5c-fp16pc-profile`, `p5c-fp16pc-chk-profile`, `p5c-fp16pc-chk-profile-r16` |
| p6a re-check (60 s windows) | `p6a-fp16-recheck`, `p6a-fp16pc-recheck`, `p6a-int4pc-recheck`, `p6a-fp16pc-chk-recheck` |
| speech 1.9 users, text 114 (same card) | `p6b-speech-sweep-none`, `p6b-text-coloc-recheck` |
| all-reduce 88.9 µs … 4.0 GB/s, topology PHB | `p7d-allreduce/20261114T174226-697a6b7` |
| LLM-L 90 / 32 / 16 users, batch-1 TPOT, weights/KV; LLM-S 112.5 / ≥ 200 | `p7b-l-fp16tp2-sweep`, `p7b-l-int4-2rep-sweep`, `p7b-l-int4-1rep-sweep`, `p7b-l-fp16tp2-svc`, `p7b-l-int4-1rep-svc`, `p7b-s-best-1rep-sweep`, `p7b-s-best-2rep-sweep`, `p7b-roofs` |
| comm share 4.0–4.7 % | `p7e-l-fp16tp2-profile-r1/20261114T200215-8e7d14d`, `p7e-l-fp16tp2-profile-r1/20261114T205006-8e7d14d` |
| speech split 20 / co-located 2.7 / MPS 5.5 users | `p7d-speech-split-recheck`, `p7c-speech-split-sweep`, `p7c-speech-coloc-recheck`, `p7c-speech-coloc-mps-recheck` |

## B. How my measurement protocol changed (v1.1–v1.7)

I amended my own measurement protocol seven times, each after a measurement exposed a weakness. Each amendment
applied to every run after it; earlier results were never edited.

| Version | Change | What forced it |
|---|---|---|
| 1.1 | no repeated prompts per trace; fresh server state per run | a 220-request trace from 265 sentences repeated ~32 % of prompts, which a prefix cache would reuse whole |
| 1.2 | `finish_reason`, output length and cap-hit on every run; trace-replay capacity for the baseline | dev-model runs looped to the 256-token cap; a real baseline sweep would cost > 10 GPU-h |
| 1.3 | idle-start calibration of the replay; GPU UUIDs | the uncalibrated validation failed; idle GPUs start at a low clock; cards differed |
| 1.4 | relaxed SLO tier; censored strict result for request-level batchers | O1's throughput gain was invisible at a 1 s TTFT bound |
| 1.5 | separate vLLM environment; same-session ablation pairs; fair vLLM settings; a fourth replay input variant | library conflict; card-to-card spread as large as the effects |
| 1.6 | ≥ 60 s measured window per sweep point; text load pool | P5's 12–45 s windows never reached steady state |
| 1.7 | sustained card test; one-card waterfall | capacity tracked each card's power-capped clock (~2× spread) |

## C. Per-phase capacity tables

**LLM-S, strict users (strict = relaxed for vLLM), by session and card** (busy clock at the capacity point):

| Configuration | P5 session 2 `GPU-6326f303` (v1.5 windows) | p6a `GPU-f7cdccaf` | p7a `GPU-3de20c73` |
|---|---|---|---|
| vLLM FP16 | 50 (861 MHz) | 28.1 (496) | 35.2 (567) |
| + prefix caching | 100 (1002) | 56.3 (482) | 78.1 (636) |
| + INT4-AWQ | 70 (895) | 35.0 (563) | 44.3 (658) |
| + chunked prefill | 180 (925) | 90.0 (535) | 113.8 (659) |

Sources: `p5b-*-sweep-strict`, `p6a-*-recheck`, `p7a-*-recheck`. P5 values used the v1.5 protocol (≈ 12–45 s windows).

**O1 and baseline:** O1 dynamic(16) relaxed 6.0 users (`p4-o1-dyn16-sweep`, card `GPU-a0ffb577`), static(16, 2 s)
3.0 users (`p4-o1-static16-sweep`), both strict censored (`p4-o1-dyn16-censored`, `p4-o1-static16-censored`).
