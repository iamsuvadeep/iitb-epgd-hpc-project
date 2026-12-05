# P4 implementation notes: request-level batching (O1), spec v1.4 tiers, figures, batching simulator

Decisions taken *within* the architecture during P4 (the spec and architecture are unchanged). Numbers here cite run
IDs. Anything without a run ID is labelled as a **prediction** or an ad-hoc diagnostic.

## 1. Spec v1.4 plumbing (ADR-011): two SLO tiers
- **Two verdicts per run.**
  - `summary.json` carries `slo` (strict, the headline) and `slo_relaxed` (P95 TTFT ≤ 5 s, TPOT ≤ 100 ms, success ≥
    99 %; text mode only, `None` in speech mode). Goodput stays on the strict tier.
- **Older runs.**
  - Pre-v1.4 runs get their relaxed verdict from `requests.jsonl` inside `llmserve analyze` / `aggregate`
    (`aggregate.with_relaxed`).
  - No measured file is edited. Points that needed this carry `relaxed_backfilled: true`.
- **Early stop.**
  - A run stopped at bound X has a strict verdict of fail.
  - Its relaxed verdict is a fail only if X ≥ 5 × the relaxed TTFT bound (25 s). Otherwise it is `None` (unknown):
    a run cut at 5 s says nothing about the 5 s tier.
- **Sweeps.** `sweep.tier: strict | relaxed` picks the SLO the search judges. Every event records both verdicts.
- **Censored strict test** (`censored_strict: true`):
  - The config validator forces open loop, text, trace `text-r0.05-n70-s1-*` and no `sweep:` block.
  - `llmserve sweep` runs the repeats and tops up from earlier valid runs on the same trace.
  - It then writes `sweep.json` with `method: censored strict test …`. When the point fails, the label is "< 0.05
    req/s (< 0.5 users), censored".
- **Replay tiers.**
  - `replay.tiers: {strict, relaxed}`. Each tier has its own (b) validation run.
  - Inputs, calibration and the (a) structure check are shared.
  - Without `tiers` the v1.3 layout is written unchanged. It reproduces the committed P3 `replay.json`.

## 2. The O1 engine (`backends/hf_batched.py`)
- **Policies.**
  - **static(B, timeout):** batches form on the arrival side. They close at B requests, or at `timeout` after their
    first arrival. Closed batches queue FIFO.
  - **dynamic(max_batch, max_wait):** batches form on the dispatch side when the GPU frees up, from up to
    `max_batch` of the oldest requests. If fewer are waiting, it dispatches once the oldest has waited `max_wait`.
  - Both are request-level: a running batch admits nobody.
  - The policies are pure objects driven by a clock (asyncio in the server, a virtual clock in the tests and the
    simulator), so all three run exactly the same scheduling code.
- **Our decode loop.**
  - Left padding. `position_ids = cumsum(mask) − 1`, with pads set to 1.
  - `logits_to_keep=1` in the prefill. All-position logits would be ~4 GB at B = 64.
  - Greedy argmax, using the library's `DynamicCache`.
  - Finished rows are still fed (their slot is computed): these are the *idle slots*.
  - Each row's stream ends when that row finishes, not when the batch does.
- **Correctness checks** (smoke tests, `tests/test_smoke_batched.py`):
  - At B = 1 the loop equals `generate` token for token.
  - At B = 4 it equals the library's own batched `generate` on the same padded batch.
  - B = 4 vs B = 1 differs in FP16. In an ad-hoc M1 diagnostic (dev model, not a result), 1 of 4 rows was identical
    in FP16 on MPS and 4 of 4 in FP32 on CPU. So the difference is FP16 rounding in batched, padded matmuls, not a
    bug. P4-AC5 measures it on the T4.
- **Waste accounting (AC4).** Per batch, with prompts L_i, longest L = max L_i, generated g_i, D = max(g) − 1 decode
  steps:
  - padding = B·L − ΣL_i;
  - idle = B·D − Σ(g_i − 1);
  - waste fraction = (padding + idle) / (B·L + B·D).
  - Counted per batch in `/stats` and in one `batch {json}` line per batch in `server.log`.
- **Server-side times.** `perf_counter_ns` is the same monotonic clock the client uses (same machine), so
  `t_start_ns` / `t_end_ns` / `enqueue_ns` line up with the client's `t_send_ns` (head-of-line figure).

## 3. Offline batch-size lever (`llmserve batchbench`, AC2)
- **Workload.** The same decode loop as the server, with no HTTP and no queue. The B prompts are the first B of a
  seeded test permutation, so the sets are nested.
- **Timing.**
  - One untimed warm-up per shape, then 3 timed repeats.
  - The device is synchronised before every clock read.
  - Natural output length, with `max_new_tokens` = 256.
- **Out of memory.** An OOM is recorded and larger B are skipped. Any other error fails the run.
- **H2 clean measure (`step_full_ms`).** The median step while **every** row is active. Later steps still compute
  the finished rows, which mixes idle-slot waste into the step time.
- **Fields stored for the roofline prediction:** `weight_bytes`, `n_params` and `kv_bytes_per_token` (from the
  model config), plus the padded prompt length per B.

## 4. Figures added in P4 (`analysis/figures.py`, all from `results/` only)
- **F1** (one per batchbench run):
  - **Measured:** step time and tokens/s against B.
  - **Prediction, roofline lower bound:** max(bytes/BW, FLOPs/F), from `analysis/roofline.py`.
  - **Prediction, "roofline + B=1 overhead":** the measured − roofline gap at B = 1, added at every B. This assumes
    the per-step launch/Python cost does not grow with B; the figure shows whether that holds.
  - **Roofs** come from the **same card** (`roofline.roofs_for`, matched by UUID, nearest in time). Without them,
    no prediction line is drawn and the figure says why.
  - **Sustained roof** = the median TFLOP/s of the largest measured matmul. The T4 power-caps (P3 analysis).
- **F2:**
  - The relaxed SLO line is drawn next to the strict one. The TPOT bound is the same in both tiers, so it is
    drawn once.
  - Tiered replays draw one capacity line per tier. One that is not validated says so.
  - When several replays share the same service-time runs (P3's file, P4's two-tier file), the newest is drawn
    (it re-derives the same strict numbers).
- **F3:**
  - One row per configuration, with separate strict and relaxed panels.
  - Solid bar = real sweep; hatched = trace replay, faded if not validated; ◀ = censored upper bound.
  - A real sweep replaces a replay of the same configuration and tier.
- **Head-of-line figure** (one per non-profiled `hf_batched` load experiment):
  - **Which run:** the highest rate that meets the relaxed SLO (else the lowest rate), taking the repeat with the
    median P95 TTFT.
  - **Left panel:** TTFT against arrival time, over grey bands for the running batches.
  - **Right panel:** TTFT CDF split by "GPU busy at arrival" (strictly after a batch's start: a batch holds only
    requests enqueued before it began).

## 5. Batching simulator (`analysis/batchsim.py`): a planning aid, predictions only
- **Why.**
  - AC3 needs real sweeps for ≥ 2 policy settings, and each sweep costs GPU hours. The simulator picks which two,
    and their `start_rps`, so the sweeps don't waste probes.
  - It also puts a prediction on record before each measurement.
  - It never replaces a sweep: SPEC 7.5 replay is valid only for one-at-a-time servers.
- **How it works.**
  - A discrete-event simulation that drives the **server's own policy objects** on a virtual clock.
  - Step-time model: prefill(B, L) = p0 + p_seq·B + p_tok·B·L and step(B, ctx) = s0 + s_seq·B + s_ctx·B·ctx. Set from
    the fake model's schedule, from the roofline plus a B = 1 overhead, or by a least-squares fit to a batchbench run.
  - Per-sample prompt and output lengths come from the baseline's back-to-back runs (the `req done` lines in
    `results/p3-baseline-svc/*/server.log`).
- **Validated by tests** (`tests/test_batchsim.py`):
  - hand-computed schedules;
  - max_batch = 1 reproduces trace replay's Lindley recursion exactly;
  - the least-squares fit recovers known coefficients;
  - on the fake model, fed a real run's send times, it reproduces the **real O1 server's** P50 and P95 TTFT (±20 % /
    30 ms).

### 5.1 Predictions before batch A (PREDICTIONS, not measurements)
**Command:**

```
python -m llmserve.analysis.batchsim --roofs results/p3-roofs/20261109T184640-9bc91b5 \
       --kv-bytes-per-token 114688 --policy dynamic:1:0 static:4:500 ... --out docs/notes/P4-batchsim-pre-batchA.json
```

- **Step model** = roofline + B = 1 overhead:
  - Roofs `p3-roofs/20261109T184640-9bc91b5`, the same session and card as the service-time runs: 239.2 GB/s and
    24.2 TFLOP/s sustained.
  - Weights 6 425 499 648 B and 3 212 749 824 parameters, from the baseline's load info.
  - KV 114 688 B/token: 28 layers × 2 × 8 KV heads × 128 × 2 B, from the model config.
  - The B = 1 overhead is calibrated on the baseline's median TPOT (39.1 ms) and median TTFT (0.109 s) over
    `p3-baseline-svc`. This gives step(B, ctx) ≈ 38.9 ms + 0.48 µs·B·ctx, of which 12.1 ms per step is the
    overhead above the roofline.
- **Sanity check against the validated replay.** At B = 1 (`dynamic:1:0`) the simulator gives 0.249 strict and
  1.344 relaxed users. The validated replay (`p4-baseline-replay`) gives 0.243 strict and 1.36 relaxed (pending its
  (b) run). Two independent methods agree within 3 %.

| policy | predicted strict capacity (users) | predicted relaxed capacity (users) |
|---|---|---|
| dynamic(max 1, wait 0) = baseline | 0.249 | 1.34 |
| static(B=4, 500 ms) | 0.222 | 1.75 |
| static(B=8, 1 s) | none (fails at the lowest rate) | 1.99 |
| static(B=16, 2 s) | none | 4.92 |
| dynamic(max 4, wait 0) | 0.249 | 7.07 |
| dynamic(max 8 / 16 / 32 / 64, wait 0) | 0.249 | 11.84 |
| dynamic(max 16, wait 100 ms) | 0.238 | 11.84 |

**What the simulator predicts, and why** (hypotheses for the analysis note):
1. **The strict tier does not move.** At λ ≈ 0.025 req/s the P95 TTFT comes from the few requests that arrive while
   another request is being served. Under request-level batching they still wait for the whole running batch (head-of-line
   blocking, H3). Batching shortens the queue but not the wait for a running batch. So the censored strict test should
   end "< 0.5 users".
2. **The relaxed tier rises ~9×** with dynamic batching (1.34 → 11.8 users).
   - The capacity is still set by head-of-line blocking, not by GPU throughput.
   - A batch lasts as long as its *longest* output: ~100+ tokens × ~40 ms ≈ 4–5 s. That is about the relaxed TTFT
     bound itself.
   - The step time barely grows with B (memory-bound: the weights, 6.4 GB, dominate the bytes), so the GPU still has
     throughput to spare at the predicted capacity.
3. **max_batch above ~8 does not matter for dynamic(wait 0).**
   - At 1.18 req/s the average batch is 5 and the largest seen is ~13. The batcher regulates itself, because each
     batch lasts about as long as the arrivals that build the next one.
   - Waiting (`max_wait` 100 ms) slightly hurts the strict tier and doesn't help the relaxed one.
4. **Static is worse than dynamic.**
   - A static batch waits for size or timeout even when the GPU is idle.
   - Closed batches cannot merge when the GPU frees up.
- **Bring-up run in batch A** (`p4-o1-bringup`, dynamic(max 16, wait 0) as in its config
  `hf_batched_t4_dyn16.yaml`; this line first said max 64, a slip: with batches of at most 5 the simulator gives the
  same schedule for both; trace `text-r0.4-n70-s1-ec374b59`):
  - **Prediction:** P95 TTFT 3.53 s, P50 TTFT 1.12 s, P95 TPOT 40 ms, mean batch 1.6, largest batch 5.
  - It is a diagnostic run, used to check the simulator (and the overhead assumption) against reality.
- **Assumptions that batch A tests:**
  - The 12 ms/step overhead does not grow with B. Batchbench measures this directly; if it is wrong, the model is
    refitted on batchbench.
  - Outputs keep their B = 1 lengths under FP16 batching (AC5).
  - Server overheads are the same as the baseline's.
- After batch A the simulator is re-run with `--batchbench <run>`, and that prediction picks the two sweep settings.

### 5.2 Batch A against the predictions, the refit, and the predictions before batch B
**What batch A measured against §5.1** (measured values cite their runs; card GPU-0c2ab7e1 for all of batch A):

- **Bring-up** (`p4-o1-bringup`, runs `20261110T071435-7af9183`, `…071814…`, `…072154…`): P95 TTFT 4.24 / 4.21 /
  4.22 s against the predicted 3.53 s; P50 1.67 / 1.70 / 2.01 s against 1.12 s; P95 TPOT 47.5–48.0 ms against 40 ms;
  mean batch 1.67 (largest 6) against 1.6 (5). **The prediction was ~17 % too optimistic.**
- **Cause 1: the decode step grows with B far above the roofline** (`p4-batchbench/20261110T065224-7af9183`, roofs
  `p4-roofs/20261110T064938-7af9183`, same card, 235.4 GB/s):

  | B | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
  |---|---|---|---|---|---|---|---|
  | measured step (ms, median of 3) | 35.5 | 36.4 | 40.6 | 49.8 | 73.6 | 115.0 | 196.5 |
  | roofline (ms, prediction) | 27.4 | 27.6 | 27.8 | 28.4 | 29.5 | 31.7 | 36.2 |

  The §5.1 assumption "the overhead above the roofline does not grow with B" is **refuted**: 8 ms at B = 1, 160 ms
  at B = 64. The fit below charges 7.3 µs per (sequence × context token) per step, **15×** the time to read that
  token's KV cache at 235.4 GB/s (114 688 B ÷ 235.4 GB/s = 0.49 µs). Hypothesis (to be tested by the profiled runs
  of batch B): the attention path in eager `transformers` (SDPA with an explicit padding mask, GQA key/value
  expansion, cache concatenation every step) moves or recomputes far more bytes than the KV read itself.
- **Cause 2: the server is slower than the bare loop.** The server's own batch log (`batch {…}` lines) shows
  ~39 ms per step at B = 1 against batchbench's 35.5 ms, and ~136 ms per prefill against ~98 ms. Only 0.16–0.38 ms
  per step lies *outside* the timed step (per-row detokenise and stream), so the extra time is inside the GPU step.
  Hypothesis (to be tested by the profile): kernel launches are CPU-bound at small B, and in the server the asyncio
  thread (HTTP streaming) competes for the GIL with the worker thread that launches them. Consistent with it: the
  bring-up card ran at a *higher* busy SM clock than during batchbench (median 750 vs 645 MHz) and still stepped
  slower.

**Refit** (`StepModel.fit(batchbench, server_batches)`, tested in `tests/test_batchsim.py`):
- relative least squares (each row weighted by 1/measured, so B = 1 counts as much as B = 64; the absolute fit
  missed B = 1 prefill by 2×);
- plus one constant per step and per prefill that only the server's batches switch on (126 batches from the three
  bring-up runs). A per-row server term was tried and dropped: fitted on B ≤ 6 it came out negative (−0.8 ms·B),
  which extrapolates to a server faster than the bare loop at large B;
- result: prefill(B, L) = 36.2 + 2.70·B + 0.392·B·L ms; step(B, ctx) = 36.42 + 0.501·B + 7.32·10⁻³·B·ctx ms (server
  overhead +5.1 ms per step, +36.7 ms per prefill);
- **in-sample** on the bring-up: P95 TTFT 4.44 s (measured 4.21–4.24), P50 1.66–1.67 s (1.67–2.01), P95 TPOT
  49.5 ms (47.5–48.0). In-sample is not a validation: batch B tests the model out of sample.

**Predictions before batch B** (`docs/notes/P4-batchsim-pre-batchB.json`; PREDICTIONS, not measurements):

| policy | strict capacity (users) | relaxed capacity (users) |
|---|---|---|
| dynamic(max 1, wait 0) = baseline | 0.242 | 1.34 |
| **dynamic(16, 0 ms)**, swept setting 1 | 0.242 | **6.59** |
| **static(16, 2 s)**, swept setting 2 | none (fails at the lowest rate) | **3.42** |
| dynamic(max 8 / 32 / 64, wait 0) | 0.242 | 6.59 |
| dynamic(max 4, wait 0) | 0.242 | 5.20 |
| static(16, 1 s) / static(8, 1 s) | none | 1.80 |
| static(32, 4 s) | none | 5.57 (not robust: see below) |

- **Relaxed gain predicted ~4.9× over the baseline**, no longer ~9×: the per-sequence step cost (cause 1) makes the
  long batches longer.
- **Why static(16, 2 s) and not static(32, 4 s).** On the sweep's own trace (n = 225, seed 1) static(32, 4 s) sits
  on the 5 s bound at every load (P95 TTFT 4.4–5.7 s from 0.2 to 0.6 req/s, pass and fail alternating), because a
  lone request already waits ~4 s for its group to close. Its "5.57 users" is one lucky passing rate, and a real
  sweep (which assumes pass below the knee, fail above) would give a coin-flip answer. static(16, 2 s) is monotone
  with a clear knee. A 1 s timeout forms smaller groups and saturates earlier (fails at 0.2 req/s). So static has a
  sweet spot: too short a timeout costs throughput, too long a timeout eats the TTFT budget.
- **Predicted sweep paths** (`analysis.capacity.capacity_search`, the sweep's own algorithm, driven by the simulator
  on the sweep's traces; run time = trace + drain + ~45 s startup per run, a guess):
  - dynamic(16, 0 ms) from 0.2 req/s: 0.2 ✓, 0.4 ✓, 0.8 ✗, 0.6 ✓, 0.7 ✗; confirm 0.6 and 0.7 ×3 → bracket
    [0.6, 0.7] req/s = **6.0 users**, 9 runs, ~1.3 GPU-h;
  - static(16, 2 s) from 0.2 req/s: 0.2 ✓, 0.4 ✗, 0.3 ✓, 0.35 ✗; confirm ×3 → bracket [0.3, 0.35] req/s =
    **3.0 users**, 8 runs, ~1.8 GPU-h;
  - the sweep's answer (±10 %, n = 225) is coarser than the simulator's own search (±2 %, n = 265): 6.0 vs 6.59 users.
- **Censored strict test** on `text-r0.05-n70-s1`: dynamic(16, 0 ms) P95 TTFT 1.27 s (fails 1.0 s: "censored"; at
  0.05 req/s the batches are of size 1, so it behaves like the baseline, whose measured P95 on this trace was
  1.21–1.27 s); static(16, 2 s) P95 2.22 s, P50 2.13 s (every lone request waits the 2 s timeout).

## 6. Batch A: tooling problems found and fixed
- **The T4 smoke check never ran.** The batch driver trimmed lines with `xargs`, which also strips quotes, so
  `-k "not server"` became `-k not server` and pytest looked for a file named `server`. The `| tail` hid pytest's
  failure behind rc = 0. Fixed in `platforms/kaggle/run_batch.sh` (pure-bash trimming; `!` lines run with
  `pipefail`). The check is re-run in batch B.
- **`make kaggle-merge` flagged the batchbench run as invalid**: it validated every new run directory as a load run
  (needs `requests.jsonl`). It now routes `batchbench.json` directories to `validate_batchbench_dir` (test added).
- **Workload stats "conflicts"** (`results/workload/fleurs_en_hi_{test,dev}.stats.json`): the Kaggle copies lack the
  per-tokenizer token statistics the Mac computes (the local files are a superset; manifest hashes identical). Local
  copies kept, as in P3.
- **Accelerator:** batch A ran on a GPU T4 x2 session; every run used device 0 (`GPU-0c2ab7e1…`, recorded in each
  `meta.json`). Batch B asks for T4 x1, as planned.

## 7. Open items
- None for the implementation. Results and their analysis: `docs/analysis/P4-batching.md`.
