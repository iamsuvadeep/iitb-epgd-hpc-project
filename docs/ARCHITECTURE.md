# ARCHITECTURE

**Protected file** (owners: student + guide session). It fixes the *interfaces, layout and data formats* that
make experiments comparable. Internals of each module are the developer's choice: record them in
`docs/notes/` and `PROGRESS.md`. Changing anything here needs a change request.

## 1. Core invariant

> **Every LLM backend serves the same HTTP API, and the load generator is backend-agnostic.**
> A configuration change, never a code change in the client, switches baseline ↔ own batcher ↔ vLLM.

```
            saved trace (JSONL)                                  results/<exp>/<run_id>/
                   │                                                     ▲
                   ▼                                                     │ requests.jsonl, summary.json
  ┌──────────────────────────┐   HTTP (SSE stream)   ┌──────────────────────────────┐
  │  loadgen (open-loop,     │ ────────────────────▶ │  LLM backend (one of):       │
  │  asyncio, own process)   │ ◀──────────────────── │   hf_sequential  (baseline)  │
  └──────────────────────────┘                       │   hf_batched     (O1, ours)  │
        │ speech mode                                │   vllm           (O2/O3)     │
        ▼                                            │   fake           (tests)     │
  ┌──────────────────────────┐  /v1/audio/...  ┌─────┴──────┐                       │
  │ gateway (FastAPI):       │ ──────────────▶ │ ASR server │  └──────────────────────┘
  │ ASR → prompt → LLM;      │                 │ (Whisper)  │          ▲
  │ load balancer for        │ ── /v1/chat/completions ────────────────┘
  │ replicas (O4c)           │
  └──────────────────────────┘
  telemetry sampler (own process) ──▶ gpu.csv        torch.profiler (in-backend, windowed) ──▶ traces/
```

## 2. Repository layout

```
capstone-llm-serving/
  CLAUDE.md  README.md  PROGRESS.md  pyproject.toml  Makefile
  docs/        SPEC.md ARCHITECTURE.md PHASES.md DECISIONS.md   (protected)
               change-requests/  verification/  analysis/  notes/  (writable as described in CLAUDE.md)
  src/llmserve/
    config.py            # load + validate YAML experiment configs (pydantic or dataclasses)
    schema.py            # result record types + JSON-schema validation
    workload/fleurs.py   # build manifests (§3.1)
    workload/traces.py   # generate / load arrival traces (§3.2)
    prompts.py           # the single prompt builder used by every backend (SPEC §4.3)
    backends/
      api.py             # shared FastAPI app factory: OpenAI-compatible routes + /health + /stats
      hf_sequential.py   # baseline
      hf_batched.py      # O1: our scheduler (static + dynamic policies)
      vllm_launcher.py   # builds the `vllm serve` command line from config; no vLLM code of ours
      fake.py            # deterministic fake model with configurable service time (tests, harness checks)
    asr/server.py        # Whisper transcription server
    gateway/app.py       # speech pipeline + replica load balancer
    loadgen/client.py    # open-loop replay client
    telemetry/gpu.py     # nvidia-smi / pynvml sampler; mac fallback (psutil + torch.mps memory)
    profiling/           # torch.profiler window helper, HTA analysis, roof microbenchmarks
    eval/quality.py      # chrF++, BLEU (sacrebleu), WER (jiwer + Whisper English normaliser)
    analysis/            # aggregate runs, capacity search, figures F1–F8, Fq
    runner.py            # orchestrates one run: start server → health → telemetry → loadgen → collect → stop
    cli.py               # `llmserve` entry point (§5)
  configs/
    models/*.yaml  backends/*.yaml  experiments/<phase>/<exp_id>.yaml
  platforms/kaggle/      # notebook/driver + instructions to run experiment configs on Kaggle and return results
  results/
    traces/<trace_id>.jsonl           # committed (small)
    workload/                         # manifest stats (committed); manifests themselves in data/ (gitignored)
    <exp_id>/<run_id>/                # see §4
    runs_index.csv                    # one row per run (append-only)
  report/        report.md  figures/ (generated)  build script
  tests/         unit + integration (fake backend) + smoke (dev model, opt-in marker)
  data/          (gitignored) FLEURS cache, manifests, audio
```

## 3. Data formats

### 3.1 Manifest (`data/manifests/fleurs_en_hi_<split>.jsonl`), one row per sample
```json
{"sample_id": "test-000123", "fleurs_id": 1234, "split": "test",
 "en_text": "...", "hi_ref": "...", "audio_path": "data/audio/test/....wav",
 "audio_seconds": 9.8, "en_words": 21}
```
`results/workload/fleurs_en_hi_<split>.stats.json` holds counts, dropped rows, length percentiles, content sha256,
and (after P1) token-length percentiles under the LLM-S tokenizer.
- **Text load pool (v1.6, SPEC §4.1):** `data/manifests/fleurs_en_load.jsonl` (gitignored). It has the same row
  format; `hi_ref` is null on load-only rows, and `split` names the source split. `sample_id` prefixes keep the
  source split (`train-…`, `dev-…`, `test-…`), so the `test` IDs are unchanged.
- **Pool stats:** `results/workload/fleurs_en_load.stats.json` holds counts per split, the few-shot exclusions, and
  the SPEC §4.1 representativeness check (mean/P50/P95 prompt tokens vs `test`, pass/fail).

### 3.2 Trace (`results/traces/<trace_id>.jsonl`)
- **Header line:** `{"trace_id", "mode": "text|speech", "rate_rps", "n_requests", "seed", "manifest_sha256",
  "created"}`.
- **Body lines:** `{"i": 0, "t_offset_s": 0.0132, "sample_id": "test-000123"}`.
- Inter-arrival times are exponential with mean 1/rate.
- **Samples are drawn without replacement** (amended v1.1, ADR-008): a seeded permutation of the manifest, using the
  same seed. So `n_requests` ≤ manifest size; the generator MUST refuse a larger `n`. The `test` manifest has 265
  samples: ≥ 27 warm-up + ≥ 200 measured fits.
- **Long traces (v1.6):** a text trace with n > 265 MUST be generated from the load pool, and its header's
  `manifest_sha256` names the pool. Traces with n ≤ 265 keep using `test`, so existing traces are unchanged.
- **Drift report (v1.6):** `summary.json` gains `drift`: {first_half, second_half}, each with `n`, `ttft_p95_s` and
  `tpot_p95_s`, split by send time over measured requests. It is optional for pre-v1.6 runs.
- No `sample_id` may appear twice in one trace (unit-tested).

### 3.3 HTTP API (all LLM backends)
- `POST /v1/chat/completions` (OpenAI-compatible subset):
  - fields: `model`, `messages`, `max_tokens`, `temperature: 0`, `stream: true`;
  - response: SSE `data:` chunks with `choices[0].delta.content`, ending in `data: [DONE]`.
  - vLLM's own server satisfies this natively; our backends MUST match it closely enough that the same client
    code works.
- `GET /health` → 200 when the model is loaded and warm.
- `GET /stats` (our backends) → JSON: queue length, active batch size, batches run, padding tokens, GPU memory.
  For vLLM, scrape its `/metrics` instead.
- **ASR:** `POST /v1/audio/transcriptions` (multipart audio) → `{"text": ...}`.
- **Gateway:** `POST /v1/speech-translate` (multipart audio + `sample_id`) → SSE stream of Hindi tokens. The first
  event carries `{"asr_text", "t_asr_ms"}`.

### 3.4 Run directory (`results/<exp_id>/<run_id>/`), run_id = `<UTC yyyymmddThhmmss>-<short git sha>`

| File | Content | Committed |
|---|---|---|
| `meta.json` | SPEC §7.2 metadata + full resolved config | yes |
| `requests.jsonl` | one record per request (§3.5) | yes (gzip if > 2 MB) |
| `summary.json` | aggregates SPEC §5.2, SLO verdict, warm-up excluded count, send-lag stats | yes |
| `gpu.csv` | telemetry samples | yes (gzip if > 2 MB) |
| `server.log` | backend stdout/stderr | yes (truncated to last 2 MB) |
| `quality.json` | chrF++, BLEU, WER + library versions | yes |
| `traces/` | profiler traces | **no** (gitignored); HTA summary CSVs go to `hta/` (committed) |

### 3.5 Request record
```json
{"i": 17, "sample_id": "test-000123", "t_sched_ns": 0, "t_send_ns": 0, "t_first_ns": 0, "t_last_ns": 0,
 "chunk_times_ns": [], "n_out": 54, "finish_reason": "stop|length|null", "status": "ok|error|timeout", "error": null,
 "output_text": "...", "t_asr_ms": null, "warmup": false}
```
- `meta.json` (v1.3) adds `hardware.gpu_uuids` (every visible GPU) and `hardware.backend_gpu` (the one the backend
  used). These are optional for pre-v1.3 runs. Telemetry SHOULD add `temp_c` and `throttle_reasons` columns to
  `gpu.csv`.
- `summary.json` (v1.4) adds `slo_relaxed`, with the same fields as `slo` and the relaxed thresholds (SPEC §5.3). It
  is optional for pre-v1.4 runs; `llmserve analyze` can backfill it from `requests.jsonl` without editing the
  measured data. `sweep.json` records which tier it searched, and whether a strict result is censored.
- `finish_reason` (v1.2) is taken from the final SSE chunk (SPEC §5.1). It is optional in the schema so that runs
  recorded before v1.2 still validate. Every run from P3 on MUST record it.
- `summary.json` (v1.2) adds `output_len` {mean, p50, p95} and `cap_hit` {rate, rule: "finish_reason" | "n_out"}
  (SPEC §5.2). These are optional for pre-v1.2 runs only.

### 3.6 Replay file (`results/<exp_id>/replay.json`, v1.2, SPEC §7.5)
- **Inputs:**
  - service-time run IDs;
  - the per-sample table: sample_id, S, F, TPOT (medians) and their min–max over the repeats.
- **Per λ:** trace ID, seed, n, replayed P95 TTFT, P95 TPOT and SLO verdict.
- **Capacity:** `capacity_rps`, `capacity_users`, search resolution, and the P95 TTFT spread over 20 seeds at the
  capacity λ.
- **Calibration (v1.3):** `k_S`, `d_F`, the source run IDs, the number of idle-start requests used per run, and the
  per-run factors.
- **Capacities (v1.3):** `capacity` (calibrated), plus `capacity_uncalibrated` and `capacity_b_factors`, each with
  `capacity_rps` and `capacity_users`; `range_rel` is the largest relative deviation from the calibrated value.
  v1.5 adds `capacity_b_overall` (the SPEC §7.5 (iv) variant, with the scale factor used) whenever (ii) failed;
  `range_rel` then includes it.
- **Validation:**
  - `structure` (i): per real run, predicted and measured P95 TTFT, tolerance and pass/fail; also the per-request
    S error for idle-start and queued requests;
  - `end_to_end` (ii): for (b), and for (a) marked as the calibration source: run IDs, predicted (calibrated and
    uncalibrated) and measured P95 TTFT, tolerance and pass/fail.
- **Label:** `method: "trace-replay"`, plus `label` and `outcome` from SPEC §7.5 "Outcomes".
- **Tiers (v1.4):** from v1.4 on, capacity, validation (ii)/(iii), label and outcome are given per tier under
  `tiers: {strict: {...}, relaxed: {...}}`. The P3 file (strict only) stays as committed. A new replay for the
  relaxed tier is written to its own experiment directory.

## 4. Process model and timing rules
- The backend server, the load generator and the telemetry sampler are **separate OS processes** on the same machine.
- All latency timestamps come from the client with `time.perf_counter_ns()`; server-side timings are
  supplementary.
- The load generator is fully asynchronous. It schedules each request at `t0 + t_offset_s` regardless of in-flight
  requests (**open loop**). It never waits for a response before sending the next request.
- **Only exception (v1.2):** service-time runs (SPEC §7.5) send back to back by design. They are a separate, explicit
  run mode (e.g. `loadgen.mode: back_to_back`), recorded in `meta.json`. They are never used as load-test points.
- GPU timing inside backends (microbenchmarks, profiling) synchronises the device before reading the clock
  (`torch.cuda.synchronize()` / `torch.mps.synchronize()`).

## 5. CLI (minimum surface; extra subcommands allowed)
```
llmserve build-workload  --split test|dev              # manifests + stats
llmserve make-trace      --mode text --rate 0.5 --n 300 --seed 1
llmserve serve           --config configs/backends/<x>.yaml
llmserve run             --config configs/experiments/<phase>/<exp>.yaml   # one run → run dir
llmserve sweep           --config ...                                      # capacity search (SPEC §7.3)
llmserve replay          --config ...                                      # trace-replay capacity (SPEC §7.5) → replay.json
llmserve roofs                                                             # bandwidth + matmul microbenchmarks
llmserve analyze         <run_dir | exp_id>                                # summary + quality + HTA
llmserve figures                                                           # all figures from results/ only
```
`llmserve roofs` (v1.7, SPEC §8.4) also writes `sustained`: a list with one entry per visible GPU. Each entry has
`device`, `uuid`, `duration_s`, `tflops`, `sm_clock_mhz_p50`, `power_w_p50`, `temp_c_p50` and `throttle_reasons`.
Analysis and figures take a capacity's card clock from the same session's sustained test.

`Makefile` wraps the common paths (`make test`, `make figures`, `make report`).

## 6. Dependencies
- Python 3.11.
- Project-local `.venv` (managed with `uv`).
- Pinned files:
  - `requirements/mac.txt`: `torch==2.5.1` for MPS on macOS 13;
  - `requirements/cuda.txt`: the measurement stack on Kaggle (torch 2.5.1+cu121, transformers, our backends and
    harness);
  - `requirements/vllm.txt` (v1.5, ADR-012): the vLLM server's own stack, in a **separate venv** used only by the
    vLLM server process. It is the P4-probed set: vllm 0.7.3 with the torch, transformers, xformers and triton it
    requires (torch 2.5.1+cu124, transformers 4.49.0), all pinned. The load generator, telemetry, metrics, quality
    and analysis always run from the main venv, so the measurement path is identical for every backend (§1, §4).
    `meta.json` records both stacks' versions;
  - `requirements/dev.txt`: pytest, ruff.
- Key libs: transformers, fastapi, uvicorn, httpx (or aiohttp), datasets/soundfile, sacrebleu, jiwer, pynvml,
  matplotlib, pandas, HolisticTraceAnalysis.
- Never share the parent study-notes `.venv`.

## 7. Testing
- **Unit:** metrics maths, percentiles, trace generation, schema validation, prompt builder, scheduler policies
  (with the fake model), capacity search (against the fake backend with known service time).
- **Integration (default `pytest`):** runner end-to-end with the `fake` backend in < 60 s.
- **Smoke (marker `smoke`, opt-in):** dev model on MPS/CPU, 20 requests.
- **GPU (marker `gpu`):** only on Kaggle.

## 8. Known risks (developer must check early)
- **`google/fleurs` loading:** it used a loading script that newer `datasets` versions reject. Use a parquet
  revision (e.g. `refs/convert/parquet`) or a pinned `datasets` version; record which.
- **Llama models are gated:** access approval is needed (fallbacks in SPEC §4.4).
- **vLLM on T4 (sm75):**
  - FP16 only (pass `--dtype float16`);
  - AWQ Marlin kernels need sm80, so INT4 will use slower kernels;
  - some attention backends are unavailable.
  - Check the chosen vLLM version runs the chosen model before P5.
- **Kaggle:**
  - session limit;
  - GPU quota;
  - internet must be enabled;
  - output files must be saved under `/kaggle/working` to download them.
