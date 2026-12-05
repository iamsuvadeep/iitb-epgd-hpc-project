# P2 Baseline + measurement harness: implementation notes

Decisions made *inside* the architecture during P2, each with its reason. Numbers cite run IDs under `results/`.
Predictions are labelled as predictions. M1 numbers are **dev-only** and are never compared with T4 numbers.

## 1. Traces without replacement (spec v1.1, ADR-008, P2-AC10)
- A trace is the first *n* entries of a seeded permutation of the manifest (`workload/traces.py`). `n` larger than
  the manifest is refused; `load_trace` also rejects any trace with a repeated `sample_id`.
- **Two seeded streams:** gaps from `default_rng(seed)`, the permutation from `default_rng([seed, 1])`. So traces
  with the same seed at different rates carry the **same requests in the same order**; only the spacing changes.
  This is "common random numbers": comparisons between sweep points or configurations differ only in load, not in
  which sentences happened to be drawn.
- The P1 trace `text-r1-n120-s1-ec374b59` (17 repeats) was deleted. Its ID was **not reused**: the P1 example
  configs now point at `text-r1-n120-s2-ec374b59`, so an old ID never names new content.

## 2. Shared HTTP API and the fake backend (P2-AC1)
- `backends/api.py`: one FastAPI app for all our backends. The SSE sequence copies vLLM: a first chunk with
  `delta = {"role": "assistant", "content": ""}`, one chunk per text delta, a final empty delta with
  `finish_reason`, then `data: [DONE]`. The same client therefore measures our servers and vLLM (P5).
- `FifoEngine`: one worker task, one request at a time, arrival order. A client that disconnects marks its job
  cancelled (a queued job is skipped; a running one stops at its next token).
- **Fake model timing** mirrors a decoder: token 1 at `prefill_ms`, token *j* at `prefill_ms + (j−1)·per_token_ms`,
  so service time S = prefill + (k−1)·per_token. Deadlines are absolute, so timer jitter does not accumulate.
- **Token counting for fake runs:** `configs/models/fake.yaml` uses a built-in whitespace counter. The fake emits
  `" ok"` chunks, which are exactly one token under whitespace, Qwen2.5 and Llama-3 tokenizers (checked), so fake
  runs need no tokenizer download (Kaggle smoke test, CI).

## 3. Open-loop load generator (P2-AC3)
- A dispatcher sleeps until each scheduled time and **spawns** a task; it never awaits a response.
- **Hidden closed loop avoided:** httpx allows 100 connections by default; request 101 would wait for a free
  connection. The pool is unlimited.
- **First token** = first chunk with non-empty content (the role-only chunk carries no token). A response with no
  output tokens is recorded as `status: error, error: "empty completion"` (P1 carry-forward).
- `n_out` is counted **after** the run by re-tokenising the text (SPEC §5.1), so the event loop does no tokenisation
  during the replay.
- **Surprise: garbage-collector pauses.** The send-lag test failed only in the full test suite (P99 above the
  10 ms limit), never alone. An ad-hoc `gc.callbacks` check (a diagnostic, not a recorded run) showed CPython's
  generation-2 collections lasting tens of milliseconds in a process that had imported fastapi/torch/transformers,
  and a full collection stops the event loop. Fix: `client.run` collects
  once, `gc.freeze()`s the heap and disables the cyclic collector for the replay (reference counting still frees
  almost everything). This is a standard technique for latency-critical Python clients.
- **Early stop (SPEC §7.3: saturated runs "may stop early once P95 TTFT > 5× the SLO").** The run is aborted once
  k = n − ⌊0.95(n−1)⌋ of its n measured requests are known to have TTFT above the bound (first token later than the
  bound, or still waiting longer than it). With linear-interpolation percentiles, P95 is at least the order statistic
  of rank ⌊0.95(n−1)⌋, so k such requests prove that the P95 TTFT of the full measured set exceeds the bound: SPEC's
  condition, evaluated online. (n = 50 → k = 4; n = 180 → k = 10.)
  - **Correction (note 3 of the P2 verifier report):** the first version fired at "more than 5 %" (k = 3 at n = 50)
    and claimed the P95 "must exceed" the bound. That claim was wrong: the rule was one request short at n = 50.
    Also, the P95 in `summary.json` covers *completed* requests only, because aborted ones become errors, so it can sit
    below the bound. Example: `20261109T110252-5af3e63` (16 req/s) recorded 4.94 s. No verdict changes, since an
    early-stopped run is always marked failing and also fails its success rate.
- **Stall diagnostic:** a 5 ms ticker records every event-loop oversleep > 5 ms with the CPU time the process used
  meanwhile (`summary.json → client`). Low CPU time during a stall = the OS did not run the process (memory pressure,
  swap); high CPU time = our own code blocked the loop.

- **Flaky send-lag test (P2 verifier note 1):** the above-capacity test failed in 3 of 9 full-suite runs on the Mac
  but never alone. Its `/stats` poller ran as a *thread* in the test process, competing with the load generator for
  the interpreter lock, on a Mac that also has machine-wide pauses (§11). Fix: the poller and the silent test server
  now run as separate processes, and a send-lag failure gets **one** re-run, like SPEC §7.1's rule for real runs.
  Every other assertion must hold on the attempt that counts.

## 4. Runner and fresh state (P2-AC4, P2-AC10)
- One run = new `llmserve serve` process → `/health` → telemetry process → replay → `/stats` scrape → stop both →
  token counting → `summary.json`, `quality.json`, `meta.json` → `validate_run_dir` → append to `runs_index.csv`.
- **Fresh state = restart.** Every run, each repeat included, starts a new server process; `meta.json` records
  `backend_state: {method: restart, server_pid}` (a different pid per repeat, asserted in `tests/test_runner.py`).
- **`git_dirty`** means code/config differ from the commit. It ignores untracked files and `results/`, and
  `meta.json` lists the dirty paths (`git_dirty_paths`).
  - **Found the hard way:** the runner appends to the *tracked* `results/runs_index.csv`, so in the first fake sweep
    every run after the first recorded `git_dirty: true` (12 of 13 runs in `results/p2-fake-sweep/`). No code or
    config differed from commit `5af3e63` during those runs; the first run (`20261109T105858-5af3e63`) records
    `false`. The result files are left as recorded (never hand-edited); the flag's definition was fixed afterwards.

## 5. Capacity search (P2-AC5)
- `analysis/capacity.py`: doubling from `start_rps` until the SLO fails, then at most 3 bisection steps, stopping when
  the bracket's half-width is within 10 % of its midpoint. Probe points get 1 run; the two bracketing points get
  3 runs in total, and their verdict is the SLO verdict of the **medians** over the repeats (SPEC §7.1 reports
  medians). If confirmation flips a verdict, the bracket moves to the neighbouring probed point. Runs with invalid
  send lag are re-run (up to 2 times).
- **Expected value, derived** (full derivation in `tests/test_capacity.py`): the fake backend is an M/D/1 queue.
  With D = 100 ms and prefill 20 ms, Erlang's waiting-time distribution gives P95(W) = 0.98 s at
  **λ\* = 8.59 req/s (ρ = 0.86), i.e. 85.9 users**. It is evaluated with 80-digit decimals because the series
  alternates; checked against a 10⁶-request simulation and the Pollaczek–Khinchine mean.
- **Finite-trace bias (prediction, then measurement).** Each probe replays only 200 requests from an empty queue, so
  the queue's tail has less time to build than in steady state, and the measured capacity is biased upward.
  Prediction from a discrete-event simulation of the same traces: 9–10 req/s. Measured with the real server
  (`results/p2-fake-sweep/sweep.json`): **10.0 req/s = 100 users, bracket [10, 12] req/s**, ratio 1.16 to λ\*,
  inside AC5's ±20 %.
  - 10 req/s passed in 3 valid runs: `20261109T110331-5af3e63`, `20261109T110417-5af3e63`,
    `20261109T110441-5af3e63`.
  - 12 req/s failed in 3: `20261109T110309-5af3e63`, `20261109T110504-5af3e63`, `20261109T110526-5af3e63`.
  - A wiring test with a 60-request trace showed the effect in its extreme form (test run, not kept): with only
    60 × 18 ms ≈ 1.1 s of configured work in total, even a burst cannot push P95 TTFT past 1 s, and the sweep kept
    doubling far beyond the server's saturation rate. **Lesson:** a capacity
    test only sees overload if the trace's total work (n × S) is much longer than the TTFT bound.
- Three fake-sweep runs had P99 send lag > 10 ms (`…110139…`, `…110236…`, `…110354…`) and were re-run as the
  protocol requires. Cause: the Mac was deep in swap (heavy apps open; `sysctl vm.swapusage`, not recorded). The
  late sends came in bursts on consecutive requests, the signature of the whole process being paused.

## 6. Quality (P2-AC6)
- chrF++ = sacrebleu `CHRF(word_order=2)` (primary); BLEU = sacrebleu defaults, corpus level; WER = jiwer after the
  Whisper English normaliser, whose spelling table is read from `openai/whisper-large-v3-turbo` at the pinned commit
  `41f01f3f…` (`normalizer.json` sha256 `bf1c507d…`, identical to the copy in whisper-small).
- Tests pin the sacrebleu README values (BLEU 48.53, chrF2 59.73) and hand-computed WERs.
- Run convention: every request is scored (warm-up included; quality does not depend on timing); a failed request
  counts as an empty translation in `all`, and `ok_only` scores successes alone.

## 7. Telemetry and profiling (P2-AC7)
- The sampler is its own process. Its sources, in order: NVML → nvidia-smi → mac fallback. The mac fallback records
  host CPU %, host memory, the server's RSS/CPU and MPS memory read from the server's `/stats` (MPS allocator
  counters live only inside the server process). It cannot read GPU utilisation without root. Unknown fields stay
  empty, never zero.
- `t_ns` uses `perf_counter_ns`, which is system-wide monotonic on macOS and Linux, so telemetry lines up with
  request timestamps.
- **Rate (P2 verifier note 5):** a sampler scheduled at exactly 5 Hz achieves 4.98–4.9999 Hz over a run, measured as
  (n − 1) intervals / span (e.g. the Kaggle smoke runs: 4.99993–4.99997 Hz), just under SPEC §8.3's "≥ 5 Hz". The
  default is now 10 Hz. Configs that already ran keep their recorded `hz: 5`.
- `profiling/window.py`: `ProfileWindow` (context manager) and `TimedProfiler` (start/stop by elapsed time, ticked per
  decode step). It synchronises the device before opening and closing the window. Tested on CPU and MPS (valid
  Chrome trace JSON with `aten::` events). Wiring it into the serving loop under load is P3-AC5.

## 8. Baseline backend `hf_sequential` (P2-AC2)
- `generate` with FP16 weights, the library's default KV cache, one request at a time, all torch work on one
  dedicated thread (the event loop stays free for `/health`, `/stats` and new connections).
- **Pure greedy:** `do_sample=False` and `repetition_penalty=1.0`. Qwen2.5's `generation_config.json` ships
  `repetition_penalty: 1.05` (and Llama-3.2 ships sampling defaults). Leaving them on would make "greedy" differ
  between backends. **Carry-forward to P5:** vLLM applies the model's `generation_config` by default, so it must get
  `--generation-config vllm` or `repetition_penalty: 1.0` per request.
- **Per-token streaming:** transformers' `TextIteratorStreamer` flushes at spaces, i.e. one chunk per Hindi *word*,
  which would delay TTFT and coarsen ITL. `DeltaStreamer` emits after every token and holds back only an incomplete
  UTF-8 character, like vLLM's incremental detokeniser.
- **macOS 13.2 + torch 2.5.1 on MPS: three platform gaps hit in sequence.**
  1. `torch.isin` on int64 → "only works on floating types on MPS for pre MacOS_14_0". Replaced by the exact
     broadcast-equality test `(x[..., None] == t).any(-1)` inside transformers' generation modules.
  2. `cumsum` on int64 → "Support has been added in macOS 13.3". Computed in int32 and cast back; exact while values
     stay < 2³¹ (positions here are < 600).
  3. The SDPA attention path crashed inside MPSGraph (`mps_matmul: incompatible dimensions`, LLVM abort). The dev
     config uses `attn_implementation: eager` (plain matmul + softmax). On the T4 the default `sdpa` stays.

  Patches 1–2 apply only on macOS < 14 with device mps, and are unit-tested against the reference ops.
- **The dev model's output is poor**, and the same on CPU FP32 as on MPS FP16 (identical text), so it is the 0.5B
  model, not FP16 numerics. Greedy decoding often loops ("एक बार एक बार…") until the 256-token cap. That makes
  dev-model service times long. It also previews why quality must be checked per configuration (P3-AC4).
- **Speed surprise (measured in a standalone script, not a recorded run):** for this 0.5B model at batch 1, CPU FP32
  decoded faster than MPS FP16. With ~0.5 G parameters, each token is hundreds of small
  kernel launches, and per-launch overhead dominates the arithmetic. This is the "small kernels" regime. It is not
  the T4 regime that H1 tests, where the 3B weights (6.4 GB per token) make memory bandwidth the bottleneck.
- Under heavy swap, decode inside the server slowed down by a large factor in an ad-hoc check (not a recorded
  run). Before the reported dev runs the student closed the heavy apps. The reported per-token times are in §11.

## 9. Figures (P2-AC8)
- `llmserve figures` reads only `results/`. F2 = two panels (P95 TTFT, P95 TPOT; never two y-axes in one plot), log
  y, x = offered users with λ on the top axis, median with min–max bars, hollow markers for points with < 3 valid
  runs, dashed SLO lines. One PNG per (platform, model), so M1 and T4 never share axes. Experiments with the same
  `series` label (one experiment per rate) form one curve.
- Colours: the dataviz reference palette's first categorical slots (blue, orange, aqua), in fixed order.

## 10. Kaggle (P2-AC9)
- The repo has no remote. The code travels as a `git bundle` (whole history in one file) uploaded as a private
  Kaggle Dataset; cloning it keeps the commit SHA that every `meta.json` records. Nothing is pushed and no token is
  needed for P2. The notebook cell finds the bundle by its first bytes (`# v2 git bundle`), not by its name.
- **Python version.** Kaggle's image runs Python 3.13.16 with torch 2.11.0+cu130. ARCH §6 fixes Python 3.11, and the
  first attempt failed exactly there (`llmserve requires a different Python: 3.13.16 not in '<3.12,>=3.11'`). So
  `smoke.sh` builds a project-local **Python 3.11 venv with `uv`** and installs `requirements/cuda.txt`: **torch
  2.5.1+cu121** (the same torch release as on the Mac) plus the harness at the Mac's versions. The cu121 build runs on
  Kaggle's newer driver (580.178.04, CUDA 13.0), which supports older CUDA builds.
- **Second surprise:** Kaggle notebooks export `MPLBACKEND=module://matplotlib_inline.backend_inline`, which the
  clean venv does not have. matplotlib rejected it on import, and 2 figure tests failed on Kaggle only
  (`results/p2-kaggle-smoke-pytest.txt`: 186 passed, 2 failed). `figures.py` now forces the Agg backend before
  importing matplotlib; a regression test sets the same variable.
- **Smoke-test results** (`results/p2-kaggle-smoke-env.txt`, experiment `p2-kaggle-smoke`, commit `a3c94a4`):
  - the session had 2 × Tesla T4 (compute capability 7.5); in the venv, torch sees CUDA and an FP16 matmul runs on
    the GPU;
  - one fake-backend experiment (S = 100 ms, 60 requests at 5 req/s), 3 repeats, each with a fresh server (pids
    780, 790, 799): `20261109T161353-a3c94a4`, `20261109T161408-a3c94a4`, `20261109T161424-a3c94a4`. All 40
    measured requests ok in each; P95 TTFT 0.204–0.206 s; send-lag P99 1.18–1.32 ms (the Kaggle VM is far steadier
    than the 8 GB Mac); SLO met; all three validate;
  - telemetry used the **NVML** path at 5.0 Hz on both GPUs.
- **Observation for P3:** with no process on the GPU, NVML reports **448 MB "used"** on the T4 (idle: SM clock
  300 MHz, ~12–14 W) in all three smoke runs. Recent drivers count reserved memory as used, so P3/P5 memory
  breakdowns (F4) must subtract this idle baseline instead of attributing it to the model.
- **Two CUDA versions (P2 verifier note 8):** `hardware.cuda` is the CUDA version the *driver* supports (13.0 on
  Kaggle). From now on `meta.json` also records `hardware.torch_cuda`, the CUDA runtime torch was built with (12.1
  for torch 2.5.1+cu121), read in a child process so the load generator never imports torch. The smoke runs predate
  this field; their torch build shows in `versions.torch` = `2.5.1+cu121`.
- Choose **GPU T4 x1** for P3–P6 (SPEC: 1 GPU); keep T4 x2 for P7.

## 11. Dev-model baseline runs on MPS (P2-AC4, P2-AC8): dev-only results
All runs: `hf_sequential`, Qwen2.5-0.5B-Instruct FP16 @ `7ae55760`, eager attention, M1 GPU (MPS), macOS 13.2;
traces with seed 1 (the same 70 requests, in the same order, at every rate); 20 warm-up + 50 measured. **Dev-only:**
never compared with T4 numbers.

**λ = 0.03 req/s (0.3 users), `results/p2-dev-baseline/`:** 4 runs, 3 with valid send lag.

| run | send-lag P99 (ms) | P50 / P95 TTFT (s) | P50 / P95 TPOT (s) | output tok/s | chrF++ |
|---|---|---|---|---|---|
| `20261109T113727-7088c61` | **27.99 (invalid)** | 34.7 / 154.3 | 0.168 / 0.201 | 4.18 | 11.48 |
| `20261109T122225-7088c61` | 8.91 | 18.4 / 102.3 | 0.159 / 0.193 | 4.16 | 11.48 |
| `20261109T130733-7088c61` | 6.92 | 16.1 / 79.4 | 0.151 / 0.178 | 4.18 | 11.48 |
| `20261109T142956-27b950e` (re-run) | 5.32 | 14.9 / 111.7 | 0.156 / 0.191 | 4.19 | 11.48 |

Median over the 3 valid runs (`results/p2-dev-baseline/aggregate.json`): **P95 TTFT 102.3 s** (min–max 79.4–111.7),
**P95 TPOT 0.191 s** (0.178–0.193), **output 4.18 tok/s**, success 100 %. SLO: fails at every load (TPOT alone is
~2× the 100 ms bound).

What this shows, as queueing:
- Service time is long: 27 of 70 outputs (39 %) hit the 256-token cap because greedy decoding loops, and the mean
  output is 170.5 tokens (`20261109T122225-7088c61`). With ~0.16 s/token that is ~27 s of decode per request, so
  at λ = 0.03 req/s the server is busy ρ ≈ 0.03 × 27 ≈ 0.8 of the time. That is a *prediction* from these measured
  numbers, and it fits the measured ~4.2 tok/s ≈ 0.8 × (1 / 0.16 s). At ρ ≈ 0.8, waits dominate TTFT
  (P50 14.9–34.7 s), while a request that finds the server idle sees only the prefill: the smallest TTFT in the
  valid runs is 0.43–0.74 s (`…122225…`, `…130733…`, `…142956…`).
- **Determinism:** all 70 output texts are identical across the three repeats `…113727…`, `…122225…`, `…130733…`
  (checked sample by sample), so chrF++ = 11.48 and BLEU = 0.55 in every run. Greedy decoding through our server is
  reproducible, a property P4/P5 quality comparisons rely on. (The scores are low because the 0.5B model translates
  badly, see §8.)
- **Send lag.** The invalid run had 556 event-loop stalls > 5 ms (max 107 ms) with ~0.2 ms of CPU time each. A busy-
  spinning probe (ad-hoc diagnostic, not a recorded run) was also descheduled for tens of ms. So these are
  machine-wide pauses
  (8 GB Mac under memory pressure, constant page compression), not client code. With n = 70, P99 is effectively the
  second-worst send, so one stall can invalidate a 45-min run. Per SPEC §7.1 the run was kept and re-run
  (`llmserve run --top-up`, `20261109T142956-27b950e`). The runner now re-runs invalid repeats automatically.

**λ = 0.06 and 0.12 req/s (`results/p2-dev-load-r0.06/`, `results/p2-dev-load-r0.12/`):** 3 runs each, all with
valid send lag, all **saturated and stopped early** (`early_stop_ttft_s = 5`): the 20 warm-up requests already queue
more work than the server can clear, so measured requests 20–22 waited > 5 s and the run stopped after 23 sends. No
measured request completed, so no percentile exists: F2 draws them as censored "> 5 s" markers. Runs:
`20261109T135233`, `…140008`, `…140742` (0.06) and `20261109T141520`, `…141913`, `…142306` (0.12), all `-7088c61`.

Figure: `report/figures/F2_latency_mac_qwen-qwen2-5-0-5b-instruct.png` (from `results/` only).

## 11b. Smoke test with the dev model (ARCH §7)
`tests/test_smoke_dev.py` (marker `smoke`, opt-in) starts the real `hf_sequential` server with the dev model and sends
20 requests at once (max_tokens 16). It checks that `/health` turns 200 only after the warm-up generation, that
responses are SSE-streamed in several per-token chunks, that requests finish strictly in arrival order with each one
starting after the previous one ends (FIFO, one at a time), that identical inputs give identical outputs, and the
`/stats` counters. It passed on the M1 (2026-11-09, 43 s). It is a functional check, not a reported run.

## 12. Llama-3.2 tokenizer: official vs mirror (P1 carry-forward, before P3)
Access is granted. The official `tokenizer.json` (`meta-llama/Llama-3.2-3B-Instruct` @ `0cb88a4f`, sha256
`79e3e522…`) is **not byte-identical** to the unsloth mirror's (`6b9e4e7f…`), but:
- the vocabularies are equal, and the chat templates are identical;
- re-tokenising all 265 rendered test prompts and all 265 Hindi references gives **identical token ids**;
- the only config difference that matters at all is that the mirror sets a `pad_token`. Our greedy,
  single-sequence prompts never pad.

`configs/models/llm_s.yaml` now pins revision `0cb88a4f`, and `make workload` regenerated both stats files with the
official tokenizer. Every count is unchanged: shared prefix 203 tokens, prompt p50 233
(`results/workload/fleurs_en_hi_test.stats.json`, manifest `ec374b59…`).
