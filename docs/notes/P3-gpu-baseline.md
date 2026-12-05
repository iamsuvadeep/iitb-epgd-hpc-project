# P3 implementation notes: GPU bring-up, service-time runs, trace replay, roofs, profiling

Decisions taken *within* the architecture during P3 (the spec and architecture are unchanged). Numbers here cite run
IDs; anything without one is labelled as an ad-hoc diagnostic or a prediction.

## 1. Output-length plumbing (AC7a, SPEC §5.1/§5.2, U8)
- **finish_reason** is the last non-null `choices[0].finish_reason` in the stream. Only `stop` and `length` are
  stored; anything else (none sent, `abort`) is stored as `null`. The schema field is optional, so the 26 P2 run
  directories still validate (`tests/test_output_length.py::test_every_committed_run_dir_still_validates`).
- **output_len** = {n, mean, p50, p95} of n_out over *measured successful* requests (same population as the latency
  percentiles). n_out is still the client's re-tokenised count (SPEC §5.1), never the server's.
- **cap_hit**: rule `finish_reason` only if *every* such request carries one; otherwise the whole run uses rule
  `n_out` (n_out ≥ max_new_tokens). One run never mixes rules. The rule and `max_new_tokens` are stored next to the
  rate.
- `llmserve analyze` re-derives both and flags a mismatch (`cap_hit_rate`, `n_out_*`); pre-v1.2 summaries are only
  checked on the fields they have.

## 2. Service-time mode `loadgen.mode: back_to_back` (AC7b, SPEC §7.5 step 1, ARCH §4)
- **Config:** `warmup_split: dev`, `warmup_n: 20` and `warmup_seed` are required in this mode and forbidden in
  open-loop mode, so a typo cannot silently turn a load test into a service-time run (or the reverse). Early stop and
  a `sweep:` section are rejected: it is never a load test.
- **Warm-up samples:** the first 20 of a seeded permutation of the dev manifest without the two few-shot IDs
  (`traces.warmup_sample_ids`, stream `default_rng([seed, 2])`, independent of the trace streams). Their IDs and the
  dev manifest hash go into `meta.json → config.loadgen`.
- **Request order:** warm-up i = 0..19, then the trace rows in trace order as i = 20..284. The trace only fixes the
  order; its `t_offset_s` is ignored and `meta.offered_rps` is null.
- **Warm-up count:** explicit (`summarize(..., n_warmup=20)`), because SPEC §7.5 says the 10 % rule does not apply
  (it would give 29 for 285 requests). `analyze` reads it back from the resolved config.
- **Client:** request i+1 is sent after request i's stream has ended (or failed). `t_sched_ns` = the moment the
  client is free, so send lag measures only the client's own overhead.
- **Server check:** `FifoEngine` now reports `max_in_system` (peak queued + running, sampled at each submit) in
  `/stats`. Back-to-back must give 1; the open-loop control test gives > 1.
- **Quality:** `quality.json` gains a `measured` block (non-warm-up requests only). For a service-time run this is
  exactly the 265 test samples: the AC4 reference. The older `all` block still includes warm-up rows, scored against
  the dev references that the runner adds to the manifest.

## 3. Trace replay (AC7c, SPEC §7.5, ARCH §3.6)
- **Exact bisection.** `numpy`'s `default_rng(seed).exponential(scale=1/λ)` scales one fixed set of standard
  exponential draws, so a trace at rate λ has offsets (rate-1 offsets) / λ exactly (`test_arrivals_scale_exactly_with_rate`).
  Lindley waits are non-decreasing in every arrival gap shrinking, so the SLO verdict is monotone in λ. The search
  doubles from `start_rps`, then bisects geometrically until hi/lo − 1 ≤ 2 %; capacity = lo (a tested passing rate).
- **Finite-trace guard.** If the SLO still holds when all n requests arrive at once (span < 0.1 % of the shortest S),
  the trace cannot bound capacity and replay stops with an error rather than reporting a huge rate.
- **Zero capacity.** If P95 TPOT or the zero-load P95 TTFT already breaks the SLO, no queue can fix that: capacity 0
  with the reason in `capacity.note`.
- **Validation (b) is planned and predicted by the replay itself.** `replay.json → validation.b.plan` holds the rate
  (capacity rounded *down* to 0.001 req/s, so the run never exceeds the replay capacity), the trace (written to
  `results/traces/`), and the predicted P95 TTFT *before* the run exists. After the run, re-running `llmserve replay`
  fills in the measurement and the verdict.
- **Fake backend with variable lengths.** `length_mode: hash`: k = min + (sha256(last user message) mod range),
  deterministic per sample, like greedy decoding.
- **Bias of S = client-side E2E (found while testing).** On the M1 fake backend, back-to-back E2E exceeded the fake's
  exact server busy time by a median 5.7 ms (p10–p90: 3.6–6.6 ms). This is request-in latency (client, HTTP, FastAPI,
  queue hand-off; the TTFT excess is the same size), and it was an ad-hoc diagnostic, not a recorded run. A busy server
  overlaps it with the job ahead, so replay over-counts each queued job's occupancy by that much.
  - With S ≈ 75 ms that is +7.6 % of S, and queueing amplified it to +18 % in P95 TTFT. At ρ ≈ 0.75 the wait is very
    sensitive to S.
  - With S ≈ 0.32 s the replay was +2.8 % / +4.2 % off the real run (same ad-hoc check). This is why the AC7c
    accuracy test and the recorded harness check use S ≈ 0.32 s.
  - SPEC §7.5 defines S as the median E2E, and on the T4 S is seconds (prediction: ~2.5 s), so the bias there is
    expected to be < 1 % of S. The real validation runs check this; it is not assumed.

## 4. Roofs (AC2, SPEC §8.4)
- One run = `results/<exp_id>/<run_id>/{meta.json, roofs.json, gpu.csv}` with 3 timed repeats of every benchmark
  inside the run (`validate_roofs_dir` checks ≥ 3). `meta.json` is the normal schema; a microbenchmark has no model,
  trace or seed, so they are recorded as `none (microbenchmark)` / 0.
- **Copy** (`dst.copy_(src)`, 1 GiB FP16, bytes = 2 × size) is the primary bandwidth roof. **Read** (`src.sum()`,
  bytes = size) is also reported, because batch-1 decode mostly streams weights in.
- **Matmul:** square FP16 GEMMs n ∈ {2048, 4096, 8192}; the best median is the roof. The device is synchronised
  before and after each timed block of 20 iterations.

## 5. HTA dependency
- HTA 0.5.0 declares `jupyterlab` (≈ 70 extra packages). Its code imports only pandas, plotly, numpy, networkx, pydot,
  psutil and yaml. `requirements/hta.txt` pins HTA and those dependencies, installed with `--no-deps` on both
  platforms.
- `profiling/trace_analysis.py` also computes its own busy/idle summary (union of kernel/memcpy/memset intervals,
  kernel counts, `cudaLaunchKernel` CPU time), which is independent of HTA. An HTA failure is written to
  `hta/error.txt` and never fails the run.

## 6. Kaggle workflow (AC1)
- `platforms/kaggle/run_batch.sh <batch file>`: one `llmserve` command per line (or `!shell`). Each line runs in
  order; a failure is logged and the batch continues. At the end, new files under `results/` are zipped to
  `/kaggle/working/<batch>.zip`, and profiler traces go to a separate zip.
- `setup.sh`: Python 3.11 venv, cuda + hta requirements, manifests, and LLM-S weights at the pinned revision into the
  HF cache. `HF_TOKEN` is read with Kaggle's own Python from Kaggle Secrets, before the venv is first on PATH, and is
  never printed.
- On the Mac, `make kaggle-merge ZIP=…` adds new files, skips identical ones, refuses conflicting ones, merges
  `runs_index.csv` row by row, and validates every new run directory.
