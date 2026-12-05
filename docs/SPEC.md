# SPEC: High-Performance LLM Inference and Serving for Speech Translation

**Course:** ME 766 "HPC for AI and Machine Learning", IIT Bombay. Capstone project.
**Due:** Thursday 3 December 2026. **Spec version:** 1.7 (2026-11-12).
**Changes since 1.0:**
- v1.1 (ADR-008): no repeated prompts within a trace, and a fresh backend state for every run (§7.1, ARCH §3.2).
- v1.2 (ADR-009): output-length and cap-hit tracking (§5.1, §5.2, §5.4); trace-replay capacity for one-at-a-time
  backends (§7.5).
- v1.3 (ADR-010, CR-001): state-dependent calibration of replay inputs for idle-GPU starts, and a 3-part validation
  (§7.5); GPU UUIDs in every run (§7.2); throttle telemetry (§8.3).
- v1.4 (ADR-011): relaxed text SLO tier, reported next to the strict headline (§5.3); censored strict result for
  request-level batchers (§7.3); replay at both tiers, plus two wording fixes (§7.5).
- v1.5 (ADR-012): same-session rule for ablation pairs (§7.2); fair vLLM settings (§6.2); overall-speed variant
  (iv) for failed replay checks (§7.5); separate vLLM environment (ARCH §6).
- v1.6 (ADR-013): ≥ 60 s measured window for GPU sweep points, with a drift report (§7.1, §7.3); a text load pool
  for long traces (§4.1); P5 capacities re-checked under v1.6; best LLM-S configuration fixed (§6.2).
- v1.7 (ADR-014): a sustained card test on every GPU each session (§8.4); capacities always quoted with card and
  sustained clock (§7.2); a one-card waterfall for F5 (§9); H7 judged on GPU time, with latency interference
  reported (§2).
**Owners:** the student and the guide session. This file is **protected**: development sessions must not edit it.
To change it, raise a change request (`/raise-cr`), see `CLAUDE.md`.

Requirement keywords: **MUST** = required for the project to pass verification; **SHOULD** = expected unless a
recorded change request drops it; **COULD** = only if time allows; **WON'T** = explicitly out of scope.

---

## 1. Objective

Deploy an open-source LLM as a **translation service** and make it faster, measurably, using HPC techniques.
- **Techniques:** batching, quantisation and efficient KV-cache memory management.
- **Evaluation:** inference latency, throughput and concurrent-user capacity.
- **Workload:** the FLEURS dataset, English → Hindi. Two modes:
  - **text mode:** gold English transcripts → LLM → Hindi text;
  - **speech mode:** English audio → Whisper ASR → LLM → Hindi text.

The project is graded on **measurable performance improvement**, not on building an application. Every design
choice below serves that.

### 1.1 Course rubric → where this spec satisfies it

| Course expectation | Satisfied by |
|---|---|
| Working baseline | §6.1 baseline backend; Phases P2–P3 |
| Identify bottlenecks with profiling tools | §8 profiling requirements; P3, P4, P7 analyses |
| ≥ 2 HPC optimisation techniques | §6.2 O1 batching, O2 paged KV + continuous batching, O3 INT4 quantisation, O4 multi-GPU |
| Quantify improvements through benchmarks | §5 metrics, §7 protocol, waterfall figure F5 |
| Reproducible code, performance plots, concise report | §9 deliverables; P8 |
| Measurable improvement in time / throughput / scalability / memory / utilisation | Headline metric §5.3 (users per GPU at SLO), plus F2–F8 |

## 2. Hypotheses (the report MUST confirm or refute each with data)

Predictions use the measured roofs of the actual GPU (§8.4). Nominal NVIDIA T4: 320 GB/s, 65 TFLOP/s FP16 tensor, 16 GB.

- **H1 (decode is memory-bound):** at batch 1, LLM-S FP16 time per output token is within 1.5× of
  weight bytes ÷ measured bandwidth (≈ 6.4 GB ÷ 320 GB/s ≈ 20 ms).
- **H2 (batching amortises weight reads):** decode step time grows sub-linearly with batch size B up to B ≥ 32, so
  output tokens/s rises ≥ 10× from B = 1 to B = 32.
- **H3 (scheduling matters):** continuous batching with a paged KV cache sustains more users at the SLO than our own
  request-level dynamic batching, because it removes padding and head-of-line blocking.
- **H4 (prefix caching):** the shared few-shot prompt prefix (§4.3) is a large part of every prompt, so prefix
  caching lowers P50 TTFT under load.
- **H5 (quantisation is a memory lever):** INT4 weights free memory for the KV cache. INT4 raises capacity for a
  model that barely fits (LLM-L) more than for one that fits easily (LLM-S). Batch-1 latency on a T4 may *not*
  improve, because dequantisation costs compute.
- **H6 (multi-GPU):** for LLM-L, two INT4 replicas give more capacity than FP16 tensor parallelism across 2 T4s.
  Tensor parallelism pays an all-reduce every layer over PCIe.
- **H7 (speech pipeline):** in speech mode on one GPU, LLM decode dominates GPU time. Whisper's encoder costs a fixed
  ~30 s window per utterance, whatever the audio length.
  - **How H7 is judged (v1.7):** on GPU *time*, as worded: GPU busy time per process (vLLM vs ASR), from the
    profiler traces. Separately, the report states what sets speech *latency* and capacity when both processes
    share one GPU: time-slicing between them, measured as the ASR slowdown when it overlaps LLM decode.

Refuting a hypothesis is an acceptable outcome. Hiding or not reporting one is not.

## 3. Scope

| Priority | Item |
|---|---|
| MUST | Text-mode serving of LLM-S on 1 GPU: baseline, profiling, O1, O2, O3, quality check, capacity results |
| MUST | Measurement harness: open-loop load generator, metrics, telemetry, profiling, analysis, plots |
| MUST | Report + reproducibility package |
| SHOULD | Speech mode: Whisper ASR stage + gateway, end-to-end SLO results (P6) |
| SHOULD | Multi-GPU comparison on 2 GPUs (P7) |
| COULD | One data point on a newer GPU (e.g. Modal L4); llama.cpp edge point on the M1; CUDA-graph or speculative-decoding ablation |
| WON'T | Text-to-speech, model training/fine-tuning, web UI, authentication, cloud autoscaling, Kubernetes |

**Cut rule (checkpoint 2026-11-22):** if P5 is not verified by end of 22 Nov, P6 shrinks to "ASR as an offline
pre-pass + per-stage timing" and P7 to configurations (a) and (c) only (§6.2 O4). Record the cut in `PROGRESS.md`.

## 4. Workload

### 4.1 Dataset
- **FLEURS** (Hugging Face `google/fleurs`, CC-BY-4.0), configs `en_us` (source audio + transcript) and `hi_in`
  (Hindi reference). Sentences are aligned across languages by the FLEURS `id` field.
- **Join:** inner join on `id` within a split. One English utterance per `id`: the first by row order, so the
  choice is deterministic. Reference = the `hi_in` `raw_transcription` of the same `id`. Report the dropped-row count.
- **Splits:** `dev` supplies the few-shot examples only. `test` is the evaluation and load workload. `train` is unused,
  except as part of the text load pool below.
- **Text load pool (v1.6, ADR-013):** for traces longer than the `test` manifest allows (§7.1 60 s rule).
  - **Contents:** every unique `en_us` sentence (one per FLEURS `id`, same first-row rule) from `train`, `dev` and
    `test`, excluding the few-shot IDs. Text only: no audio is downloaded for it.
  - **Rows:** those with a Hindi reference (the joined `test` samples) carry it. All other rows are load-only.
  - **Quality and the §5.4 guard:** quality is computed only on rows with a `test` Hindi reference. Output length
    and cap-hit rate are computed on all measured requests, and also on the `test` subset for comparison with the
    reference.
  - **Representativeness check (MUST):** the pool's mean prompt tokens under the LLM-S tokenizer must be within
    ±10 % of the `test` manifest's. Its P50/P95 are reported next to the test values. If the check fails, raise a
    CR before using the pool.
  - **Scope:** the pool is used only when n > 265. Traces with n ≤ 265 still come from `test`. Speech mode uses
    `test` audio only; a speech trace needing n > 265 needs a CR.
- Manifests are versioned by content hash. Audio stays local (cache, gitignored) and is never committed.

### 4.2 Request types
- **Text request:** source = English `raw_transcription`; expected output = Hindi translation.
- **Speech request:** source = English audio (16 kHz mono, as provided); the ASR transcript feeds the same LLM prompt.

### 4.3 Prompt and decoding (identical for every backend)
- Chat template of the model, with:
  - a fixed **system prompt** ("You are a professional English→Hindi translator. Output only the Hindi translation.");
  - **2 fixed few-shot pairs** from the `dev` split (chosen once, IDs recorded in config);
  - then the source sentence.
- The system prompt plus examples are the **shared prefix**. Its token count MUST be recorded.
- **Decoding:** greedy (temperature 0), `max_new_tokens = 256`, stop at EOS. No sampling anywhere.
- Throughput experiments MUST use the natural output length (no `ignore_eos`). Report tokens/s alongside requests/s.

### 4.4 Models

| Role | Primary | Fallback (if access/compat fails; record in PROGRESS) |
|---|---|---|
| LLM-S (main) | `meta-llama/Llama-3.2-3B-Instruct`, FP16 | `Qwen/Qwen2.5-3B-Instruct` |
| LLM-S INT4 | AWQ or GPTQ 4-bit checkpoint of the same model (prebuilt or self-quantised; method recorded) | same, for fallback model |
| LLM-L (multi-GPU) | `meta-llama/Llama-3.1-8B-Instruct` FP16 + an INT4 (AWQ/GPTQ) checkpoint | `Qwen/Qwen2.5-7B-Instruct` (+ AWQ) |
| ASR | `openai/whisper-large-v3-turbo`, FP16, language=en, task=transcribe | `openai/whisper-small` |
| Dev model (M1 only) | `Qwen/Qwen2.5-0.5B-Instruct` | any ≤ 1B instruct model |

- **No bf16 on T4.** Every model on a T4 runs in FP16.
- **Same model for the whole MUST scope.** Switching LLM-S after P3 requires a CR.

## 5. Metrics (definitions are normative)

### 5.1 Per-request (client-side, monotonic clock, nanoseconds)
- `t_send`: request written to the socket.
- `t_first`: first non-empty content token received.
- `t_last`: final chunk received.
- **TTFT** = t_first − t_send.
- **E2E** = t_last − t_send.
- **TPOT** = (E2E − TTFT) / (n_out − 1), for n_out ≥ 2.
- **ITL**: gaps between successive streamed chunks.
- **n_out**: output tokens, counted by re-tokenising the returned text with the model's tokenizer (backend-independent).
- **finish_reason** (v1.2): from the final SSE chunk: `stop` (EOS) or `length` (`max_new_tokens` reached); null if
  the backend sent none.
- **Speech mode adds:**
  - t_asr_done (gateway-reported);
  - TTFT_speech = t_first − t_send, where t_send is when the full utterance audio has been uploaded. We do not model
    streaming ASR, so "after the speaker stops" is the moment the upload completes.

### 5.2 Per-run aggregates
- P50/P90/P95/P99 of TTFT, TPOT, E2E and ITL.
- Achieved request rate and output tokens/s over the measurement window (excluding warm-up).
- Success rate.
- **Output length (v1.2):** mean, P50 and P95 of n_out over measured successful requests.
- **Cap-hit rate (v1.2):** fraction of measured successful requests with `finish_reason = length`. If a backend
  sends no finish_reason, use n_out ≥ `max_new_tokens`, and record which rule was used.
- **Goodput** = requests/s that met the SLO.
- GPU: peak memory allocated/reserved, time-averaged utilisation, memory-bandwidth utilisation if available.
- Backend: KV blocks/capacity when the engine exposes them.
- **Quality:** chrF++ (primary) and BLEU (sacrebleu, default settings, version recorded) against the Hindi
  references. Speech mode adds ASR **WER** (Whisper English normaliser) against the `en_us` transcription.

### 5.3 SLOs and the headline metric
- **Text SLO:** P95 TTFT ≤ 1.0 s **and** P95 TPOT ≤ 100 ms.
- **Speech SLO:** P95 TTFT_speech ≤ 1.5 s **and** P95 TPOT ≤ 100 ms.
- **User model:** each concurrent user sends one utterance every 10 s on average (Poisson). So arrival rate
  λ = N_users / 10 s.
- **Capacity (headline):** the largest N_users (λ = N/10) at which the run meets the SLO with success rate ≥ 99 %.
  Found by sweep (§7.3), or for one-at-a-time backends by validated trace replay (§7.5). Reported per configuration
  as "users per GPU at SLO", with the bracketing λ values and the method (sweep or replay).
- **Relaxed text SLO (v1.4, ADR-011):** P95 TTFT ≤ 5.0 s **and** P95 TPOT ≤ 100 ms, with success rate ≥ 99 %.
  - **Use case:** non-interactive translation (documents, subtitles prepared ahead), where a few seconds before the
    first word is acceptable.
  - **Why it exists:** a request-level batcher can't add requests to a running batch. So a request arriving
    mid-batch waits for the whole batch (seconds), and its strict-SLO capacity stays near the baseline's even when
    its throughput is several times higher. The relaxed tier makes that throughput gain measurable at a latency bound.
- **Two capacities:** from P4 on, every text configuration reports its **strict** capacity (the text SLO above,
  still the headline) and its **relaxed** capacity. Every run's verdict is computed for both tiers. The relaxed
  capacity is never presented as the headline. Speech mode keeps only the speech SLO.

### 5.4 Output-length guard (v1.2)
- **Why:** a configuration whose outputs loop until `max_new_tokens` produces more tokens per request without doing
  more useful work. Output tokens/s then rises while requests/s and quality fall. Quantisation and batching can both
  change how often this happens.
- **Rule:** the P3 baseline's cap-hit rate and mean n_out on the full `test` manifest are the **reference**. Every
  later configuration's comparison MUST state its cap-hit rate and mean n_out next to the reference values.
- **Threshold:** if the cap-hit rate exceeds the reference by more than 2 percentage points, or mean n_out differs
  from the reference by more than 10 %, then:
  - the comparison MUST lead with requests/s and users at SLO, not tokens/s;
  - the analysis note MUST explain the difference, with an example output.

## 6. Systems to build and compare

### 6.1 Baseline (MUST)
- `hf_sequential`: Hugging Face `transformers` `generate`, FP16, KV cache on (library default), **one request at a
  time** (FIFO queue).
- Same HTTP API as every other backend.
- This is an honest baseline, not a strawman: no FP32, no disabled cache, no artificial delays.

### 6.2 Optimisations

| ID | Priority | Technique | Minimal definition of done |
|---|---|---|---|
| O1 | MUST | **Request batching, own implementation** on top of `transformers` | Static (fixed B + timeout) and dynamic (max batch, max wait ms) policies; scheduler unit-tested with a fake model; padding/early-finish waste measured |
| O2 | MUST | **Continuous batching + paged KV cache** (vLLM; SGLang or TGI only via CR) | Same API; prefix caching on/off ablation; KV capacity recorded; capacity sweep; fair settings (below) |
| O3 | MUST | **INT4 weight quantisation** (AWQ or GPTQ) | Weight memory, KV capacity, batch-1 TPOT, capacity and chrF++ delta vs FP16, for LLM-S (and LLM-L in P7) |
| O4 | SHOULD | **Multi-GPU placement** on 2 GPUs | Configs: (a) LLM-L FP16 tensor-parallel=2; (b) LLM-L INT4 on 1 GPU; (c) LLM-L INT4 ×2 replicas behind our load balancer; (d) speech: ASR and LLM-S on separate GPUs vs co-located |

**Best LLM-S configuration (v1.6, ADR-013):** vLLM FP16, prefix caching on, chunked prefill on (512-token
budget), with the fair settings below. P6 and P7 build on it (P7 adapts it for LLM-L).

**Fair vLLM settings (v1.5, ADR-012):** every measured vLLM run uses:
- **CUDA graphs** (no `enforce_eager`). Eager mode is allowed only as a labelled ablation;
- the §4.3 decoding: pure greedy, `repetition_penalty` 1.0, no sampling defaults from `generation_config`;
- the same `max_model_len` and `max_num_seqs` within a comparison;
- `gpu_memory_utilization` recorded, along with whether chunked prefill is on.

The probes that ran with `enforce_eager=True` are compatibility checks, not results.

Each optimisation is measured **incrementally** against the previous best and against the baseline, on the same
saved request traces.

## 7. Experimental protocol (applies to every reported number)

### 7.1 Runs
- **Warm-up:** first 20 requests (or 10 % of the trace, whichever is larger) are excluded.
- **Repeats:** every reported configuration point has ≥ 3 repeats. Report the median, with min–max as error bars.
  Exception: capacity-sweep probe points need 1 run each; the final bracketing points need 3.
- **Traces:** pre-generated, seeded, saved under `results/traces/`, and replayed identically across configurations.
- **Measured requests:** ≥ 200 per point on GPU, ≥ 50 on the M1 (dev only). Exceptions: the §7.5 validation run
  (≥ 100), low-load latency points named in PHASES, and the §7.3 censored strict test (≥ 50, v1.4).
- **Steady-state window (v1.6, ADR-013):** every GPU capacity-sweep point, probes and bracket points alike, has
  measured requests whose send times span ≥ 60 s. So n_measured ≥ max(200, ⌈60 × λ⌉), and the trace length is
  n_measured plus warm-up.
  - **Why:** at high λ a 225-request trace lasts ~12 s, and the server is still filling up when it ends. In P5 the
    second half of every bracket run had a higher P95 TPOT than the first.
  - **Pool:** traces longer than 265 requests draw from the text load pool (§4.1), still without repeats.
  - **Drift report:** split each bracket run's measured requests by send time into halves, and report P95 TPOT and
    P95 TTFT for each half. This is informational, not a gate.
- **Client health:** the load generator records send lag (actual minus scheduled send time). A run whose P99 send lag
  exceeds 10 ms is invalid and is re-run.
- **Isolation:** one experiment per GPU at a time. Nothing else on the GPU.
- **No repeated prompts (v1.1):** within a trace, every request uses a different sample (ARCH §3.2). A repeated
  prompt would let a prefix cache reuse the *whole* prompt and inflate O2 results. So H4's prefix-caching gain must
  come only from the shared few-shot prefix.
- **Fresh backend state (v1.1):** every run, including each repeat, starts with no cached prompt state. Either:
  - restart the backend; or
  - reset its prefix cache and confirm the reset (e.g. vLLM's prefix-cache hit counters back to zero).

  The method used is recorded in `meta.json` (in its resolved config or an explicit field). Warm-up requests still
  run after the reset.

### 7.2 Recorded metadata (every run)
git commit (dirty flag), config file, hardware (GPU name, count, driver, CUDA), library versions (torch,
transformers, vllm, etc.), model IDs + revisions, trace ID, seed, start/end time, platform (mac / kaggle / other).
- **GPU identity (v1.3):** the UUID of every visible GPU, and which one the backend used. Kaggle hands out different
  physical T4s that run at different clocks under the same power cap (P3: busy SM clock 735 MHz against
  1125–1170 MHz).
- **Cross-card comparisons (v1.3):** each Kaggle session measures its own roofs (§8.4). When two compared
  configurations ran on different cards, the analysis names the cards and gives both sessions' roofs.
- **Card-dependent capacity (v1.7, ADR-014):**
  - **What was found:** every Kaggle T4 measured so far runs at its software power cap (throttle reason 4) under
    load. At the same ~66–68 W, their busy SM clocks differ by up to ~2× (540–1005 MHz), with hotter cards slower.
    The best LLM-S configuration's capacity tracked that clock (90 / 114 / 180 users at 540 / 690 / 1005 MHz). The
    memory-bound batch-1 baseline barely moves.
  - **The rule:** every absolute capacity is quoted with its card UUID and that card's sustained busy clock (§8.4).
    Absolute capacities from different cards are never compared without both.
  - **The headline:** improvement factors in the report come from one-card measurements (§9 F5).
- **Same-session ablation pairs (v1.5, ADR-012):** a comparison that isolates a single change MUST be measured in
  one Kaggle session, on one card. That covers prefix caching off vs on, FP16 vs INT4, and any later on/off
  ablation.
  - **Why:** P3–P4 saw three T4s with busy SM clocks from 615 to 1125 MHz. Card-to-card differences of 10–25 % are
    as large as the effects being measured.
  - **If a pair can't fit in one session** (≤ 12 h): re-measure an anchor point of the first configuration in the
    second session (1 run at a fixed λ). Report both sessions' anchor results and roofs.
  - **Comparisons between phases** (e.g. O1 vs O2) may cross cards, with the §7.2 disclosure.

### 7.3 Capacity sweep
- Doubling λ from a low start until the SLO fails, then bisect to ±10 % of λ (or ≤ 3 bisection steps).
- Saturated runs (queue growing without bound) may stop early once P95 TTFT > 5× the SLO; mark them as failing.
- **Tiers (v1.4):** a relaxed-tier sweep uses the relaxed SLO, with an early-stop bound of 5 × 5.0 s. A run stopped
  at the strict bound (5 × 1.0 s) has a strict verdict only. A run that completes counts for both tiers, so sweep
  points can be shared.
- **Censored strict result (v1.4), only for request-level batchers** (O1: no request joins a running batch):
  - **Test:** run the configuration on the P3 low-load trace `text-r0.05-n70-s1` (λ = 0.05 req/s ≈ 2× the baseline's
    strict capacity), with 3 repeats of ≥ 50 measured requests (the PHASES low-load exception).
  - **If the median P95 TTFT of the 3 runs exceeds 1.0 s:** report the strict capacity as "< 0.05 req/s (< 0.5
    users), censored". No strict sweep is needed. Report all 3 values.
  - **If it meets the strict SLO:** a real strict sweep (§7.3) is required, or a CR if the budget doesn't allow it.
  - This is a measured negative result, not an estimate. The analysis explains it with the head-of-line mechanism
    (H3).

### 7.4 Integrity
- **Every number** in the report, `PROGRESS.md` or analysis notes MUST be traceable to a run directory under
  `results/` (run ID cited).
- **No fabricated, estimated-then-presented-as-measured, or hand-edited results.**
- Failed and surprising runs are kept and reported.
- Predictions are labelled as predictions.

### 7.5 Trace-replay capacity for one-at-a-time backends (v1.2 ADR-009; v1.3 ADR-010)
- **Scope:** text mode, backends that serve exactly one request at a time (currently `hf_sequential`). Any other use
  needs a CR.
- **Why:** the guide's prediction puts the baseline's capacity near 0.02–0.04 req/s. A real §7.3 sweep then needs
  about 2 GPU-hours per passing point (220 requests ÷ 0.03 req/s), far beyond the P3 budget.
- **Why replay is valid:** a one-at-a-time server's work on a request doesn't depend on what else is queued. The
  one exception is whether the GPU was idle just before the request started (step 2a). So queueing delay follows
  exactly from arrival times and service times (FIFO, Lindley recursion):
  - start_i = max(arrival_i, finish_(i−1));
  - finish_i = start_i + S_i;
  - TTFT_i = (start_i − arrival_i) + F_i;
  - TPOT_i is the measured value.
- **Step 1, service-time runs:**
  - where the platform allows, run step 1, the (a) runs and the (b) run on the same physical GPU (one session).
    Otherwise the analysis note names which runs used which card, with each session's roofs (§7.2);
  - send requests back to back: each one only after the previous response has fully arrived. Nothing ever queues.
    This measures service time; it is not a load test, so the open-loop rule doesn't apply to it;
  - first 20 warm-up requests from the `dev` split, excluding the few-shot IDs (the §7.1 "10 %" rule doesn't apply:
    warm-up requests are not part of the measured set); then all 265 `test` samples, measured;
  - 3 repeats, fresh backend state each (§7.1);
  - per sample: S = median E2E, F = median TTFT, TPOT = median TPOT over the repeats.
  - One of these runs MAY also serve as the P3 quality reference (full `test` manifest).
- **Step 2a, idle-start calibration (v1.3, ADR-010):**
  - **Why:** back-to-back runs keep the GPU busy, so its clocks stay high. In real open-loop runs at low load,
    most requests arrive at an idle GPU whose clocks have dropped. These start slower: P3 measured +35 ms to the
    first token and 1–3 % slower decode. A request that queues starts right after another one finishes, with warm
    clocks, which is the back-to-back condition.
  - **Real start of a request:** start_i = max(t_send_i, t_last of the previous request). The request is an
    *idle start* if start_i = t_send_i (nothing was in the system when it arrived).
  - **Factors:** from the (a) low-load runs only, over measured idle-start requests, compute k_S = median of
    S_real/S and d_F = median of F_real − F. Here S_real = t_last − start and F_real = t_first − start, and S and F
    are the step-1 values for the same sample. Take the median per run, then the median over the 3 runs.
  - **Replay (state-dependent):** a request that starts on an idle server uses S × k_S and F + d_F. A request that
    starts at the previous request's finish uses S and F unchanged.
  - The (b) run is never used to derive factors.
  - The uncalibrated replay is always reported alongside.
- **Step 2, replay:**
  - replay uses the step-2a inputs (state-dependent), and the uncalibrated inputs alongside;
  - for each λ, replay the trace the real protocol would use: same generator, seed, n and warm-up exclusion;
  - compute P95 TTFT, P95 TPOT and the SLO verdict;
  - search λ to ±2 %;
  - also report the spread (10th–90th percentile) of P95 TTFT at the capacity λ over 20 trace seeds.
- **Step 3, validation (three parts):**
  - **(i) Structure check, MUST pass.**
    - **Test:** for each real run, (a) ×3 and (b), replay its trace arrivals with that run's own per-request S_real
      and F_real. The replayed P95 TTFT must be within ±5 % (or ±0.05 s, whichever is larger) of measured.
    - **What it covers:** this is close to an identity. It only confirms the FIFO one-server structure: no
      overlap between requests, no hidden dead time between them, no send-lag distortion.
    - **What it doesn't cover:** whether the step-1 inputs are right. Parts (ii) and (iii) test that.
    - **Also report**, with no threshold: the per-request error of the calibrated inputs against S_real, separately
      for idle-start and queued requests. This tests the state-dependent assumption directly.
  - **(ii) End-to-end check.**
    - **Test:** the calibrated replay of the (b) run's trace must predict its P95 TTFT within ±20 % (or ±0.2 s,
      whichever is larger) of measured.
    - **Points:** (b) is one real run (≥ 100 measured requests) at the replay capacity, rounded to the trace
      generator's rate resolution. (a) is also reported, but it is the calibration source, so it is not independent.
  - **(iii) Capacity sensitivity.** Report the replay capacity three ways:
    - uncalibrated;
    - calibrated (step 2a);
    - with the (b) run's own idle-start factors (k_S, d_F measured in (b)), which are the real conditions at the
      capacity point.
  - **(iv) Overall-speed variant (v1.5, ADR-012), required whenever (ii) fails.**
    - **Why:** (iii) corrects only idle-start requests, so it cannot see a card that is slower for every request.
      Near a relaxed-tier knee most requests queue. P4 found exactly this: (ii) failed by −24.6 % while the (iii)
      range was 1.1 %.
    - **Variant:** replay with every request's S scaled by the (b) run's median S_real/S over **all** measured
      requests (idle-start and queued), plus the step-2a F shift for idle starts. Report that capacity.
- **Outcomes:**
  - (i) and (ii) pass and the (iii) range is within ±10 % → report the calibrated capacity, labelled
    "trace-replay (calibrated), validated". (v1.4 wording fix: the range check applies in every outcome.)
  - (i) passes, (ii) fails, and all (iii) and (iv) capacities are within ±10 % of the calibrated one → report the
    calibrated capacity with the full (iii)+(iv) range, labelled "trace-replay (calibrated); end-to-end check failed by
    <error>". No sweep is needed: the capacity under the conditions actually measured at the knee agrees.
  - (i) fails, or the (iii)/(iv) range is wider than ±10 % → the method doesn't hold. Fall back to a real §7.3 sweep, or
    raise a CR if that doesn't fit the GPU budget.
- **Disclosure:** the report states that step 2a was added (CR-001) after the uncalibrated (b) check failed. It also
  states the exact timeline (v1.4 wording fix): the idle-GPU mechanism was documented from the (a) runs while the (b)
  run was in progress, before any measured (b) request had been sent and before any (b) data was visible (P3 note,
  verifier report P3 deviation 4).
- **Tiers (v1.4):**
  - the replay reports capacity at both SLO tiers (§5.3), with the same calibration;
  - each tier needs its own (b) validation run (≥ 100 measured requests, 1 run) at that tier's replay capacity,
    and its own (ii) and (iii) checks;
  - (i) applies to every real run.

  The P3 replay covers the strict tier. The relaxed tier for the baseline is done in P4.
- **Reporting:**
  - replay results go in `results/<exp_id>/replay.json` (ARCH §3.6), with all three (iii) capacities, the (iv)
    capacity when (ii) failed, the calibration factors, and the results of (i) and (ii);
  - capacity is labelled as above, never "measured";
  - figures mark replay-derived points differently from swept ones.

## 8. Profiling and analysis requirements

1. **PyTorch profiler** (`torch.profiler`, CUDA activities) traces of the baseline and of each MUST optimisation under
   load, short windows (bounded file size).
2. **HTA** (HolisticTraceAnalysis) temporal breakdown (compute / communication / idle) and idle-time breakdown on the
   GPU traces.
3. **GPU telemetry** sampled at ≥ 5 Hz during every GPU run: utilisation, memory used, power, SM clock. SHOULD
   (v1.3) also record GPU temperature and the active clock-throttle reasons, so that a slow card can be explained.
4. **Roofs measured** on the same GPU in the same session: device memory bandwidth (large copy) and FP16 matmul
   TFLOP/s. Every roofline comparison uses these, not datasheet numbers.
   - **Sustained card test (v1.7, ADR-014):** at the start and end of every Kaggle session, on **every** visible GPU,
     run ≥ 60 s of continuous FP16 matmul (n = 8192). Record:
     - sustained TFLOP/s;
     - median busy SM clock and power;
     - temperature;
     - throttle reasons.
   - **Why:** the short burst matmul (~41–43 TFLOP/s on every card so far) finishes before the power cap engages,
     so it cannot tell a slow card from a fast one.
   - **Where it is used:** the sustained clock is the card's identifier in every capacity table and figure.
   - It is informational, not a pass/fail gate. Rerolling a session to get a faster card is allowed only if it is
     disclosed.
5. **Bottleneck notes:** one per phase P3–P7 in `docs/analysis/`. Each states the bottleneck observed, the evidence
   (trace screenshot or numbers + run IDs), and the prediction vs measurement.
6. **Multi-GPU:** communication time per step (NCCL kernels in the trace) and GPU interconnect topology
   (`nvidia-smi topo -m`).
7. **Nsight Systems** is COULD (use if it installs on the platform).

## 9. Deliverables

1. **Code:** Python package + CLI (see ARCHITECTURE), pinned dependencies for mac and CUDA, tests passing.
2. **Results:** `results/` with all run directories (large traces excluded, summaries kept), plus an index of runs
   cited in the report.
3. **Figures:** generated by one command from `results/` only. Required:
   - **F1** roofline/prediction vs measured decode step time vs batch size (P4);
   - **F2** latency–throughput curves (P95 TTFT and TPOT vs λ) per configuration, with lines for both SLO tiers
     (v1.4);
   - **F3** capacity (users per GPU at SLO) per configuration, strict and relaxed as separate bars or panels.
     Censored values are drawn as "<" markers;
   - **F4** GPU memory breakdown (weights / KV / other) FP16 vs INT4;
   - **F5** waterfall: baseline → O1 → O2 → +prefix caching → +INT4 (strict capacity, relaxed capacity and
     tokens/s). From v1.7 every bar comes from **one card in one session** (PHASES P7-AC0), with that card's
     sustained clock in the caption. Earlier cross-card values may appear only as a labelled secondary panel or
     table;
   - **F6** HTA temporal breakdown baseline vs best;
   - **F7** multi-GPU comparison (capacity, scaling efficiency, comm share) (SHOULD);
   - **F8** speech pipeline per-stage latency breakdown (SHOULD);
   - **Fq** quality table/plot (chrF++/BLEU/WER per configuration).
4. **Report:** `report/report.md` → PDF or HTML.
   - no page limit main text plus appendix.
   - **Sections:** problem; setup (hardware, models, workload); method (metrics, SLO, protocol); baseline &
     bottlenecks; each optimisation (hypothesis → change → result → explanation); multi-GPU; speech; hypotheses table
     (H1–H7 confirmed/refuted); threats to validity; reproduction guide; references.
5. **Reproduction guide:** clean clone → environment → figures from committed results (M1) → re-run any experiment
   (Kaggle).

## 10. Platforms

| Platform | Use | Constraints |
|---|---|---|
| Apple M1, 8 GB, macOS 13.2 | Development, unit tests, harness, dev-model runs, figures, report | `torch==2.5.1` (MPS); no CUDA, no vLLM; MLX likely unavailable (macOS < 13.5). M1 numbers are never compared with GPU numbers as if equivalent |
| Kaggle notebook, 1× / 2× NVIDIA T4 (16 GB, sm75) | All reported GPU results | FP16 only (no bf16/FP8); FlashAttention-2 unavailable; ~30 GPU-h/week (resets Saturday), ≤ 12 h/session; containerised (Nsight may be unavailable) |
| Modal / institute cluster | COULD (extra data point) | Only after MUST scope is verified |

Secrets (HF token, Kaggle API key, GitHub token) live in the platform's secret store or environment, never in the
repository, logs or results.

## 11. Acceptance

The project is complete when:
- all MUST items pass verification;
- SHOULD items pass or are dropped by a recorded change request or the cut rule;
- the report's numbers all trace to `results/`;
- the final verification report (P8) is PASS.

Per-phase acceptance criteria are in `docs/PHASES.md`.
