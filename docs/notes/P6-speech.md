# P6 implementation notes (speech layer, and the v1.6 re-check)

Decisions taken inside the architecture, with the reasons, plus predictions written **before** each GPU session.
Every measured number cites a run ID or a committed results file; everything else is labelled a prediction.

## 1. AC0(a): text load pool (SPEC 4.1 v1.6, ARCH 3.1)

- **What it is.** `data/manifests/fleurs_en_load.jsonl` (gitignored), built by `llmserve build-workload --split load`
  from the pinned FLEURS `en_us` TSVs of test, dev and train. Stats and the representativeness check are in
  `results/workload/fleurs_en_load.stats.json` (committed).
- **Row identity.** The 265 joined `test` samples are copied unchanged from the `test` manifest (same `sample_id`,
  `hi_ref`, audio path), so every existing test trace and every quality number keeps its meaning. Every other row is
  load-only: `hi_ref` and `audio_path` null, `sample_id = <split>-load-<rank>` (rank by FLEURS id within its split).
  So the split stays visible in the ID (ARCH 3.1), and `-load-` marks a row without a reference.
- **Uniqueness.** One row per FLEURS id (first recording, as in the manifests); an id seen in an earlier split of
  test → dev → train is kept once; a row whose English text equals an already-kept row is dropped. The last rule is
  stricter than "one per id". It guarantees that a pool trace never repeats a prompt, which is the point of
  SPEC 7.1 "No repeated prompts" (a repeated prompt lets the prefix cache reuse the whole prompt). On the real data
  both counters are 0.
- **Result** (`results/workload/fleurs_en_load.stats.json`): 1 974 rows = test 350 (265 with a reference, 85 test
  sentences that have no Hindi row), dev 148 (150 minus the 2 few-shot ids), train 1 476. **Representativeness: PASS.**
  Mean rendered-prompt tokens under the LLM-S tokenizer are 234.32 for the pool vs 234.86 for `test` (−0.23 %, limit
  ±10 %); P50 233 vs 233; P95 250 vs 252.
- **Where the test/pool boundary lives.** `traces.trace_source(mode, n, test_size)`: `test` when n ≤ the test
  manifest size (265), the pool for longer text traces, and an error for longer speech traces (SPEC 4.1: needs a
  CR). The runner finds a trace's manifest by its `manifest_sha256` (ARCH 3.2) and refuses a trace whose source
  breaks that rule (for example a short pool trace).
- **Quality on pool traces.** `quality.json` scores only rows with a `test` reference (`n_scored`) and counts the rest
  (`n_load_only`). `summary.json` gains `test_subset` (output length and cap-hit on the test samples) for the
  SPEC 5.4 comparison, next to `output_len`/`cap_hit` over all measured requests.
- **Drift** (ARCH 3.2 v1.6): `summary.json → drift` = measured requests sorted by `t_send`, split into halves (the odd
  one goes to the second), with P95 TTFT and P95 TPOT over each half's successful requests. Pre-v1.6 run summaries
  are not rewritten. The P5 evidence script already computes the same split from `requests.jsonl`.
- **Kaggle.** `setup.sh` rebuilds the pool with `--no-tokens`. If the committed stats file has the same content
  sha, it is kept unchanged (including its check); otherwise the build fails. So a Kaggle merge cannot silently
  change the pool, and the check always comes from the M1 build with the tokenizer.

## 2. AC0(b): client A/B (closes P5 verifier note 2)

- **The httpx client** is `src/llmserve/loadgen/client_httpx.py`, the P2–P4 `client.py` restored **verbatim** from
  tag `phase-4-done`: the part after the 5-line header has the same sha256 as `git show
  phase-4-done:src/llmserve/loadgen/client.py`. It is selected with `loadgen.client: httpx` (single process, open
  loop only) and recorded in `meta.json → config.loadgen.client`.
- **The server** is `configs/backends/fake_stepped_ab.yaml`, a new `engine: stepped` fake. The sequential fake can't
  stress a client: one stream at a time. The stepped fake behaves like vLLM: one global engine step releases a token
  to every active stream at the same instant, which is the burst that broke httpx in P5 session 1. Each request's
  first token comes `prefill_ms` after arrival on its own timer, so TTFT doesn't depend on the step phase and the A/B
  sees client differences, not server noise.
- **Trace and load.** `text-r8-n534-s1-b3b96422` (pool, 480 measured + 54 warm-up, ≈ 60 s). 8 req/s is the highest
  P5 rate at which httpx kept send lag valid against vLLM. Prediction: ~36 concurrent streams, step ~64 ms,
  ~560 chunks/s (from N = λ × 70 × (28 + 1.0 N) ms).
- **Order.** `docs/analysis/p6_client_ab.py run` alternates the clients (httpx, aiohttp, aiohttp, httpx, httpx,
  aiohttp), so a slow drift of the M1 affects both. `compare` writes `docs/analysis/P6-client-ab-evidence.txt`.

### 2.1 Result: TPOT agrees, TTFT does not (the AC0(b) "report and explain" branch)

All numbers are medians over the runs with valid send lag, from the two evidence files (run IDs listed there).
They are M1, fake-backend harness numbers, not model results.

| set (runs valid httpx / aiohttp) | metric | httpx | aiohttp | diff | tolerance | verdict |
|---|---|---|---|---|---|---|
| 8 req/s `ab` (4 / 4 of 6 each) | TTFT P50 | 65.99 ms | 64.27 ms | −1.72 ms | ±1.32 ms | outside |
| | TTFT P95 | 73.05 ms | 67.48 ms | −5.57 ms | ±1.46 ms | outside |
| | TPOT P50 | 64.25 ms | 64.09 ms | −0.17 ms | ±1.29 ms | within |
| | TPOT P95 | 69.25 ms | 69.20 ms | −0.05 ms | ±1.39 ms | within |
| 2 req/s `ab2` (4 / 3 of 6 each) | TTFT P50 | 66.96 ms | 64.02 ms | −2.94 ms | ±1.34 ms | outside |
| | TTFT P95 | 70.77 ms | 67.87 ms | −2.90 ms | ±1.42 ms | outside |
| | TPOT P50 | 33.03 ms | 33.10 ms | +0.08 ms | ±1.00 ms | within |
| | TPOT P95 | 35.20 ms | 35.16 ms | −0.04 ms | ±1.00 ms | within |

**Explanation.** Read the TTFT as a sum. The fake server sends the first token exactly 60 ms after the request
arrives, on its own timer. Everything above 60 ms is HTTP work: the client building and writing the request, the
server (uvicorn) parsing it, and the client's event loop noticing and parsing the first SSE chunk. Both clients
stamp `t_send` at the same point, just before they hand the request to their library
(`loadgen/client_httpx.py:94`, `loadgen/client.py:122`), so the gap is library work inside the TTFT interval.

1. **A fixed per-request cost.** At 2 req/s only a few streams are open and ~130 chunks/s arrive, so the event loop
   is almost idle. The gap there is the same at P50 and P95 (2.9 ms both). A constant shift of the whole distribution
   is what a fixed cost per request looks like. httpx spends ~7 ms above the 60 ms floor, aiohttp ~4 ms. httpx goes
   through more pure-Python layers per request (httpcore's connection pool and the h11 state machine) before the bytes
   leave and after the first chunk arrives.
2. **A load-dependent tail.** At 8 req/s, ~36 streams are open and ~560 chunks/s arrive in bursts: one engine step
   releases a token to every stream at the same instant. A first token that lands in a burst waits behind the
   other chunks the loop has to parse. httpx parses each chunk with more Python work (P5 measured aiohttp ~3× cheaper
   per chunk, commit `6da4110`), and it runs in one process where the aiohttp client runs two. So its tail grows: the
   P95 gap rises from 2.9 ms (2 req/s) to 5.6 ms (8 req/s), while the P50 gap stays at 1.7–2.9 ms. The tail term
   shrinks with concurrency, as the `ab2` set was run to test (prediction in the script docstring): confirmed.
3. **TPOT is untouched** (≤ 0.17 ms, ≤ 0.26 %). TPOT is the average gap between chunks over the whole stream. A
   fixed cost paid once per request drops out of it, and a few ms of tail delay spread over ~70 tokens is
   negligible.

**What it means for P2–P5.**
- TTFTs measured with httpx (P2–P4) carry a few ms more client overhead than those measured with aiohttp (P5 on):
  1.7–2.9 ms at P50 and up to 5.6 ms at P95 on the M1.
- That is ≤ 0.6 % of the 1.0 s strict TTFT bound, and TPOT does not move.
- The evidence file scans all 249 P2–P5 run summaries. None has a P95 TTFT within the largest gap of 1.0 s or
  5.0 s (6.3 ms, the sensitivity case below). The closest is 17.4 ms away (`p5b-fp16pc-chk-sweep-strict/20261111T071848-ea2dccd`, 0.9826 s). None has
  a P95 TPOT within the largest TPOT gap (0.22 ms) of 100 ms; the closest is 0.4 ms away. So a client offset of this size flips no P2–P5
  SLO verdict and changes no capacity. The P5 capacities were TPOT-bound anyway.
- Caveat: the gap was measured on the M1. Kaggle's CPU could give a different absolute value, but the mechanism
  (fixed cost + burst parsing) is the same, and the margin to the nearest TTFT verdict (17.4 ms) is ~2.8× the largest gap.

**Validity and disclosure.**
- 4 of 12 `ab` runs and 5 of 12 `ab2` runs have send lag P99 > 10 ms and are invalid (SPEC 7.1). They are kept and
  listed in the evidence files, and used for nothing. The worst ones coincided with other commands running on the
  M1 (loop stalls of 200–440 ms with low CPU use, so OS scheduling, not client work). 3 of the 6 `ab2` top-up runs
  (repeats 4–6, this session) were valid on a quiet machine.
- Many runs are `git_dirty`, because the A/B ran while other P6 code was being written. Each run's `meta.json` lists
  the dirty paths.
  - Most are off the text run path: `gateway/`, `asr/`, the figure code, or (5 `ab2` top-up runs)
    `platforms/kaggle/{fetch_weights.py,setup.sh}`, which an M1 run never executes.
  - Two valid `ab` runs (`p6-ab-httpx/20261111T144716-e0161cd`, `p6-ab-aiohttp/20261111T144447-e0161cd`) were recorded
    while `config.py`, `runner.py` and `analysis/capacity.py` were being edited. (An earlier handover called all
    the dirty paths "new, unimported files". That was wrong.)
  - **Sensitivity** (in the evidence file): without those two runs (3 valid runs per client left), the 8 req/s gaps
    are TTFT P50 −2.10 ms, P95 −6.28 ms, and TPOT P50 −0.22 ms, P95 −0.01 ms. The conclusion is the same: TPOT
    agrees, TTFT is outside with the same fixed-cost + tail pattern.

## 3. AC0(c): 60 s window and bracket re-check in `llmserve sweep`

- **Trace length per probe.** `sweep.window_s: 60` replaces the fixed `n_requests`: n = the smallest trace whose
  measured part (n minus the SPEC 7.1 warm-up, max(20, ⌈10 %⌉)) has ≥ max(200, ⌈60 λ⌉) requests
  (`traces.window_trace_length`; 5 req/s → 334, 20 req/s → 1 334). Text traces above 265 come from the pool.
- **Re-check.** `sweep.bracket_rps: [lo, hi]` starts the search from the P5 bracket: 3 runs at each point. If lo
  passes and hi fails, the bracket held. If lo fails, the search halves from lo until a point passes, then bisects
  (SPEC 7.3 rules, ±10 % or 3 steps). If hi passes, it doubles from hi until a point fails, then bisects. Then the
  usual confirmation (3 runs at both final points). `sweep.json → recheck` records the outcome.
- **Both tiers from one set of runs.** SPEC 7.3 v1.4: "a run that completes counts for both tiers, so sweep points can
  be shared". With `also_relaxed: true`, the strict search runs first (`sweep.json`), then a relaxed search starts
  from the strict bracket and reuses every run (`capacity.cached_probe`). It adds runs only where the relaxed verdict
  needs them, or where a run was stopped at the strict bound and so has no relaxed verdict. The result goes to
  `sweep-relaxed.json`. This saves the ~1.4 GPU-h that separate relaxed sweeps would cost; in P5 strict = relaxed at
  every bracket point (TPOT-bound). Aggregation, F3 and F5 read both files.

### 3.1 Predictions for batch `p6a` (written before the run)

Per-run cost: P5 vLLM runs took ~64 s on top of their measured window (server start, CUDA graphs, warm-up,
drain), read from `meta.json` start/end times of `p5b-*-sweep-strict`. With 60 s windows: ≈ 140 s per run, 24 runs
≈ 0.95 h, plus setup, INT4 download and roofs ≈ **1.5 GPU-h** (prediction).

The reasoning uses the P5 drift: in every bracket run the second half of the measured requests had a higher P95 TPOT
than the first (`docs/analysis/P5-engine-quant-evidence.txt`, "finite-horizon check"). With a 60 s window the server
spends most of the window near steady state, so the run's P95 TPOT should be **at least the P5 second-half value**
(prediction):

| configuration | P5 bracket (req/s) | P5 second-half P95 TPOT at lo (ms) | prediction |
|---|---|---|---|
| FP16, prefix off | [5, 6] | 87.5–87.9 | holds (≈ 88–93 ms at 5) |
| FP16 + prefix | [10, 12] | 86.8–89.2 | holds (≈ 87–94 ms at 10) |
| INT4 + prefix | [7, 8] | 89.7–95.1, still rising | **likely moves down**: 7 fails, capacity ≈ 6–6.5 req/s |
| FP16 + prefix + chunked (best) | [18, 20] | 99.1–103.1 | **likely moves down**: 18 fails, capacity ≈ 16–17 req/s ("≥ 160 robust" in P5) |

Caveat (prediction): a new card. P5 session 2's card ran ~1.5× faster per decode step than session 1's
(P5 note). If this session's card is slower, every capacity can move down, and the roofs at both ends of the batch
are the evidence for that.

### 3.2 Result of batch `p6a` (merged 2026-11-12; evidence `docs/analysis/P6-recheck-evidence.txt`)
Session 2026-11-11 18:15–20:31 UTC, code `84aad9b`, every step rc = 0, 58 run directories (4 × 14 load runs +
2 roofs), all valid (send-lag P99 ≤ 5.04 ms). The notebook had two T4s; the backend used device 0, card `GPU-f7cdccaf` (as in P5: one card).

| configuration | P5 (v1.5 protocol, ≈ 12–45 s windows) | p6a (60 s windows) | ratio | series |
|---|---|---|---|---|
| FP16, prefix off | 5 req/s = 50 users [5, 6] | **2.812 req/s = 28 users** [2.812, 3.125] | 0.56 | `p6a-fp16-recheck` |
| FP16 + prefix | 10 = 100 [10, 12] | **5.625 = 56 users** [5.625, 6.25] | 0.56 | `p6a-fp16pc-recheck` |
| INT4 + prefix | 7 = 70 [7, 8] | **3.5 = 35 users** [3.5, 3.938] | 0.50 | `p6a-int4pc-recheck` |
| FP16 + prefix + chunked 512 (best) | 18 = 180 [18, 20] | **9.0 = 90 users** [9.0, 10.12] | 0.50 | `p6a-fp16pc-chk-recheck` |

The relaxed tier gives the same brackets: TPOT, not TTFT, binds every configuration.

**Every re-check failed at the old lower point, and the search went down until it had a bracket again (AC0(c)).**
The capacities are about half of P5's. My prediction (§3.1) was "FP16 and FP16 + prefix hold, INT4 and chunked move
down ~10 %". That is **wrong for all four**: the drop is 2–5× larger than predicted, and it hits all four
configurations alike. The card caveat explains it, not the window length:
- **The card:** the busy SM clock at each capacity point was 482–563 MHz. In P5 session 2 (card `GPU-6326f303`)
  the same points ran at 861–1 002 MHz, at the same ~65–68 W software power cap and the same 73–78 °C (evidence §3).
  Clock ratios of 0.48–0.63 match capacity ratios of 0.50–0.56. P5 already found that decode speed follows the
  power-capped clock, not the bandwidth roof (`docs/analysis/P5-engine-quant.md` §2). The roofs agree again: copy
  234–238 GB/s, short 2048³ matmul 41–43 TFLOP/s. Only the sustained matmul (4096–8192) is lower: 17.8–21.0 vs
  22.3–24.4 TFLOP/s, and it dropped further at the end of the session, when the card was hotter.
- **The window:** inside the 60 s windows the drift blocks are flat at every capacity point: first- vs second-half
  P95 TPOT within 1.5 ms for FP16 + prefix and the chunked configuration (evidence §4). The 60 s rule did what it
  was meant to do: the windows are near steady state. Its own share of the drop cannot be separated from the card's,
  because the two changed together. That needs both protocols on one card, which this batch did not run.
- **Same-card ratios survive:** prefix caching 2.00× in both sessions; chunked prefill 1.60× here vs 1.80× in P5;
  INT4 / FP16 0.62 vs 0.70. The *ranking* of the configurations is unchanged.
- **Marginal point:** FP16 prefix off at 2.812 req/s passes on the median of its 3 runs (P95 TPOT 98.0 / 101.3 /
  98.8 ms; verdict on the medians, SPEC 7.1, rule since P2). One of the three runs is over 100 ms.
- **Drift caveat:** below 265 requests the traces use only the test set in a fixed order, so the two halves hold
  different sentences. INT4 + prefix at 3.5 req/s has halves of 84–86 vs 53–54 ms in all 3 runs, which is the same
  sentences each time. That is a content effect, not a time trend. The longer pool traces (`b3b96422`) do not show it.

What this means for the report:
- These become the reported O2/O3 capacities (F3, F5), with P5's values alongside, labelled "v1.5 protocol
  (≈ 12–45 s windows)", **and the card and busy clock named on every row**.
- A cross-session capacity number is only as good as its card. Every comparison stays inside one session.
- GPU time: the batch took 2.3 h of wall time vs the 1.5 GPU-h predicted. The extra came from the downward searches.

### 3.3 Consequences for `p6b` (written after p6a, before p6b runs)
- `p6b-text-coloc-recheck` now starts from p6a's bracket [9.0, 10.12]. p6b will get some card. The search moves up
  or down as needed, and the anchor is measured on **p6b's** card. So speech capacity is compared only with this
  anchor, never with p6a.
- The §4.2 encoder prediction (90–150 ms) assumed 15–24 TFLOP/s sustained. On a card like p6a's (17.8–21 TFLOP/s
  sustained, ~500 MHz busy under vLLM) it sits in the upper half of that range. The p6b roofs and telemetry decide.
  The predictions in §4 are left as committed.

## 4. Speech mode on the T4: batch `p6b` (written before the run; every number below is a PREDICTION unless it cites a file)

### 4.1 M1 findings that shaped the batch
- **FLEURS ships 32-bit float WAVs**, not 16-bit PCM: WAV format tag 3 (IEEE float), mono, 16 kHz, with a `fact`
  chunk. Python's `wave` module rejects that tag, so the first `read_wav_bytes` would have failed on every utterance
  on the T4. It is now a small RIFF chunk walk that accepts 16-bit PCM and 32-bit float, plain or EXTENSIBLE, and
  rejects anything else (tests first). All 391 extracted files (test 265, dev 126) decode, and their durations match
  the manifest's `num_samples / 16000` exactly. Commit `bd99fc7`.
- **Real Whisper path checked on the M1** (`tests/test_smoke_whisper.py`, opt-in `smoke`): Whisper tiny on the CPU,
  real test audio. It produces English transcripts close to the references, a batch-4 call returns exactly the
  batch-1 transcripts (greedy), and the server's HTTP upload route works on the raw FLEURS bytes. Dev-only, no
  numbers reported.
- **Kaggle:** `fetch_weights.py` also fetches `merges.txt`, which Whisper's slow tokenizer needs and the old patterns
  missed. `setup.sh` extracts test + dev audio for batches marked `# needs-audio`.

### 4.2 The arithmetic (Whisper large-v3-turbo, FP16, T4)
Roofs from the P5 sessions (`docs/analysis/P5-engine-quant-evidence.txt`): copy 233–239 GB/s, FP16 matmul 41–43
TFLOP/s at n = 2048 (burst) and 20–24 TFLOP/s at n = 4096–8192 (sustained). p6b measures its own roofs.

**Encoder (H7: a fixed 30 s window).**
- The feature extractor pads every utterance to 3 000 mel frames. After the stride-2 convolution the encoder always
  runs 1 500 positions × 32 layers (d = 1 280, FFN 5 120).
- Linear weights: 12 d² per layer = 19.7 M parameters, × 32 layers = 629 M. GEMM work: 2 × 629 M × 1 500 = 1.89 TFLOP.
- Attention scores and values: 4 × 1 500² × 1 280 × 32 = 0.37 TFLOP. Total ≈ 2.3 TFLOP per utterance, whatever its
  length.
- Arithmetic intensity: each weight byte is used 1 500 times, so the encoder is **compute-bound**, far above the
  ridge point (≈ 42 TFLOP/s ÷ 235 GB/s ≈ 180 FLOP/byte).
- Prediction: **90–150 ms per utterance at batch 1** (2.3 TFLOP at 15–24 TFLOP/s). Batching does **not** reduce
  the per-utterance encoder time (±10 %): it is already compute-bound.
- Waste: the test audio averages 9.73 s (P95 16.44 s; `audio_seconds`, values from the manifest and
  `results/workload/fleurs_en_hi_test.stats.json`). So ≈ 68 % of encoder FLOPs process padding.
- Prediction for asrbench's length groups: encoder time flat across short / medium / long audio (±10 %).

**Decoder (4 layers, greedy).**
- Weights read per token ≈ 171 M parameters (4 layers ≈ 105 M + the 51 866 × 1 280 output projection 66 M) ≈ 0.34 GB.
  At 235 GB/s that is a 1.5 ms per-token roofline.
- But an eager HF `generate` step launches ~100+ small kernels plus Python logits processing, so the step is
  **launch/overhead-bound**: 6–10 ms per token (prediction, by analogy with P4's 5–8 ms per step of launch overhead
  for a 28-layer model).
- Transcripts: ~21.8 words mean (manifest `en_words`) ≈ 28 tokens + EOS → **≈ 0.17–0.29 s per utterance at
  batch 1**, the larger part of the ASR time.
- At batch B the step time stays roughly the same (overhead-bound). But a batch runs until its longest transcript
  (~40 steps), so the per-utterance decoder time drops ~B-fold to 30–50 ms at B = 8. **Batching amortises the
  decoder, not the encoder.**

**ASR service time** (batch 1, alone on the GPU): 0.26–0.44 s.
- Co-located with vLLM, the two processes time-slice the T4: there is no concurrent kernel execution across
  processes without MPS. A vLLM decode step (CUDA graph, ~28–30 ms) and an encoder forward (~0.1 s) take turns.
- Prediction: ASR slows by 1.2–1.6× → S_ASR ≈ 0.35–0.6 s. LLM ITL gains spikes of up to one encoder forward.

### 4.3 Predictions per experiment

| experiment | prediction |
|---|---|
| `p6b-asrbench` (alone on the GPU) | encoder 90–150 ms per utterance at B = 1, flat in B (±10 %) and across length groups (±10 %); decoder 0.17–0.29 s at B = 1, per-utterance ~B-fold lower up to B = 8; batch 16 fits in memory |
| `p6b-speech-svc` ×3 | WER 4–7 % on the 265 test utterances (Whisper normaliser; large Whisper models are reported at ≈ 4–5 % on FLEURS English: external, not measured here). End-to-end chrF++ 0.5–2.5 points below `p6b-text-svc`. Zero-load stages: upload < 10 ms, ASR 0.26–0.44 s, LLM TTFT 40–100 ms, decode ≈ 70 tokens × 28–30 ms ≈ 2 s |
| `p6b-text-svc` ×3 | chrF++ within ±0.3 of P5's FP16 + prefix 42.89 (`p5b-fp16pc-svc`); n_out mean within 10 % and cap-hit within 2 pp of the P3 reference (SPEC 5.4) |
| vLLM at gmu 0.70 | KV cache ≈ 1 700 blocks (±300), vs 3 433 at 0.90 (`p5b-fp16pc-chk-sweep-strict`, `num_gpu_blocks`). Block = 16 tokens × 28 layers × 2 × 8 KV heads × 128 × 2 B = 1.84 MB. Enough: P5 used ≤ 11 % of 3 428 blocks at capacity |
| `p6b-speech-lowload` (0.5 req/s) ×3 | P50 TTFT_speech 0.4–0.7 s, P95 < 1.0 s; SLO pass; ASR queueing rare (ρ_ASR ≈ 0.2–0.3) |
| `p6b-speech-sweep-none` | **ASR-queue-bound:** capacity ≈ 1–2 req/s (10–20 users) at ρ_ASR ≈ 0.55–0.7. P95 TPOT far below 100 ms there (≤ 60 ms: few LLM streams) |
| `p6b-speech-sweep-dyn8` | capacity 1.5–2.5× the batch-1 sweep, ≈ 2–3.5 req/s (20–35 users), now limited by the **encoder's compute** (not amortised by batching) plus GPU time-slicing with vLLM. If it still passes at 3.96 req/s the result is an open bracket "≥ 39.6 users" (the speech window cap, SPEC 4.1/7.1) |
| `p6b-text-coloc-recheck` | the best LLM-S configuration at gmu 0.70, text mode, starting from p6a's bracket: same capacity as p6a's re-check (KV not binding) |
| `p6b-speech-profile` (3 req/s) ×3 | H7 part 1: LLM kernels 55–75 % of GPU busy time, ASR 25–45 % (encoder ≫ ASR decoder kernels). Part 2 (from asrbench): encoder time independent of audio length. Expected verdict: H7 confirmed on GPU time, but at batch 1 the ASR queue, not LLM decode, sets the speech capacity |

**Cost:** setup with Whisper and the audio ≈ 15 min, roofs ×2 ≈ 5, asrbench ≈ 10, speech svc 3 × ~13.5, text svc
3 × ~11, low load 3 × ~5, two speech sweeps ≈ 35 each, text re-check ≈ 20, profile 3 × ~4, analyze ≈ 5.
Total **≈ 3.6 GPU-h** (prediction). P6 total ≈ 5.1–5.6 of the 8 GPU-h budget, with p6a.

### 4.4 Result of batch `p6b` (merged 2026-11-12; first look, the full analysis goes into `docs/analysis/P6-speech.md`)
Session 2026-11-12 05:44–13:51 UTC, code `97e1f31`, card `GPU-ad3468ad` (device 0 of two T4s). Every step rc = 0,
51 run directories, all valid. **8 h 8 min** (student, quota page) vs the 3.6 GPU-h predicted.

Scorecard against §4.3:

| experiment | measured | prediction |
|---|---|---|
| asrbench | encoder at B = 1: 146–149 ms (short group); per utterance 152 / 157 / 163 / 184 ms at B = 2 / 4 / 8 / 16. Long group 170–173 ms per utterance at B ≥ 2. ASR decoder at B = 1: ≈ 92 ms (short), ≈ 190 ms (long); at B = 8 ≈ 37 ms per utterance (short). Throughput 4.2 → 5.1 utt/s at best (B = 4) | encoder ✓ (top of range, flat in B to B = 8); length groups ≈ +10–15 % (borderline); decoder ✓ for long, below range for short; amortisation ✓ |
| speech svc ×3 | **WER 5.87 %** on the 265 test utterances (`wer_measured`, identical in all 3 runs). End-to-end chrF++ **41.20** vs text **42.88** (−1.68). Zero-load stages P50: upload 1.5 ms, ASR 367 ms, LLM TTFT 45 ms, decode 2.58 s | ✓ all, decode a little slower |
| text svc ×3 | chrF++ 42.88 (P5 42.89); n_out 68.9; cap-hit 0 | ✓ |
| vLLM at gmu 0.70 | 1 729 KV blocks | ✓ |
| low load 0.5 req/s ×3 | P95 TTFT_speech **2.38–2.40 s: SLO FAIL** | ✗ (predicted pass) |
| speech sweep, ASR batch 1 | **0.1875 req/s = 1.9 users**, bracket [0.1875, 0.2188] | ✗ (predicted 1–2 req/s: ~6–10× too high) |
| speech sweep, dynamic(8) | **unresolved: < 0.25 req/s**. 0.25 passed once, then failed both confirmations (median 1.503 s). No passing rate below it had been probed, so the search stopped with an open bracket (a harness gap, fixed in `8a45e03`, tests first) | ✗ |
| text anchor (gmu 0.70, same card) | **11.38 req/s = 114 users** [11.38, 12.65], "upper point passed: searched upward" | ✗ ("same as p6a"): this card is faster, busy clock 665–683 vs 534–561 MHz |
| profile 3 req/s ×3 | saturated (P95 TTFT ≈ 101 s); traces captured, GPU busy 88–91 %; the HTA breakdown failed (`TypeError … dtype 'int16'`), to be computed locally | pending |

**Why the speech capacity is ~60× below text on the same card (first look; measured, not inferred).**
- **Not queueing.** At 0.125 req/s the ASR queue is P95 1.6 ms, and ρ_ASR ≈ 0.19 × 0.56 s ≈ 0.1.
- **The ASR service time itself is inflated by co-location.** Requests are split by whether another request's LLM
  decode overlapped their ASR window. Ad-hoc check, to become a committed evidence script:

  | | ASR compute P50 | P95 | encoder P50 |
  |---|---|---|---|
  | alone | ≈ 380 ms | ≈ 465 ms | ≈ 200 ms |
  | overlapped | ≈ 820 ms | ≈ 1 110 ms | ≈ 350 ms |

  Same picture in `p6b-speech-sweep-none` at 0.125, 0.1875, 0.25 and in `p6b-speech-lowload`. The two processes
  time-slice the T4 (no MPS), and Whisper's eager kernels wait behind vLLM's decode graphs: **2.2× slower ASR**.
- So the P95 of TTFT_speech ≈ P95 of (overlapped ASR) + LLM TTFT ≈ 1.1 + 0.08 s. That is already near the 1.5 s SLO
  at the lowest loads. The more load, the larger the share of overlapped requests, and the SLO fails at ~0.2 req/s.
  My prediction treated co-location as a 1.2–1.6× slowdown and the ASR queue as the limit. Both were wrong in size.
- **Dynamic batching cannot fix this.** The encoder is compute-bound and its per-utterance time does not drop with B
  (asrbench). Beyond capacity it helps throughput: at 1 req/s P95 TTFT 2.68 vs 3.97 s, and at 2 req/s 5.97 vs
  9.97 s (early stop), 1 run each. At the SLO edge both sit at ≈ 1.5 s.
- **Cost:** the measured window needs ≥ 200 requests (SPEC 7.1), which at 0.125–0.22 req/s takes 15–27 min per run.
  The batch-1 sweep alone took 3.06 h. The prediction assumed rates near 1–3 req/s.
