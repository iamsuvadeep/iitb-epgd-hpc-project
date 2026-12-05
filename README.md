# High-Performance LLM Inference and Serving: English→Hindi translation on NVIDIA T4

**Capstone project, HPC for AI and ML (ME 766, IIT Bombay; ePGD AI & DS HPC Elective).** Author: Suvadeep Ghosh.

This repository is the code submission. It contains the serving and benchmarking code, every experiment
configuration, the raw measurements behind every number in the report, and the scripts that rebuild the figures and
the report from those measurements.

## What the project does
We serve an open-source LLM (Llama-3.2-3B, "LLM-S") as an English→Hindi translation service on the FLEURS dataset,
and measure **how many concurrent users one GPU can serve at a latency SLO**: P95 time to first token ≤ 1 s and P95
time per output token ≤ 100 ms, with Poisson arrivals of one sentence per user every 10 s. We then apply HPC
techniques one at a time, on the same saved request traces, and explain each result with the roofline model,
profiler traces and queueing theory:

| Step | Technique | Code |
|---|---|---|
| Baseline | Hugging Face `transformers`, one request at a time | `src/llmserve/backends/hf_sequential.py` |
| O1 | Our own request-level batching (static and dynamic) | `src/llmserve/backends/hf_batched.py` |
| O2 | vLLM: continuous batching, paged KV cache, prefix caching, chunked prefill | `src/llmserve/backends/vllm_launcher.py` |
| O3 | INT4 weight quantisation (AWQ) | `configs/models/llm_s_int4.yaml`, `configs/backends/vllm_t4_int4_pc.yaml` |
| O4 | Two GPUs: tensor parallelism (8B "LLM-L") vs replicas behind a load balancer | `configs/backends/vllm_t4_l_*.yaml`, `src/llmserve/gateway/app.py` |
| Speech | Whisper ASR front-end, co-located with or split from the LLM | `src/llmserve/asr/server.py`, `src/llmserve/gateway/app.py` |

## Headline results
All GPU numbers are from Kaggle NVIDIA T4s (16 GB, 70 W). Each row cites the experiment under `results/` it comes
from; the report (§5.3, §6.1) gives the brackets and the analysis.

| What | Before | After | Change | Source (`results/…`) |
|---|---|---|---|---|
| Strict capacity, LLM-S, one T4 | 0.238 users | **113.8 users** | **478×** (473–532×) | `p7a-baseline-replay`, `p7a-fp16pc-chk-recheck` |
| Output tokens/s at relaxed capacity | 9.3 | 734 | ≈ 79× | report §5.3 |
| Batch-1 time per output token | 40.1 ms (HF) | 29.0 ms (vLLM) | 1.38×; 1.05× of the memory roofline | `p5b-hf-svc`, `p5b-fp16pc-svc` |
| GPU idle share (profiled windows) | 59 % | 22 % | | figure F6 |
| Translation quality, chrF++ | 42.92 | 42.88 | unchanged | `p3-baseline-svc`, `p6b-text-svc` |
| LLM-L (8B) | does not fit one T4 in FP16 | 90 users on 2 T4s (TP=2) | | `p7b-l-fp16tp2-sweep` |
| Speech (ASR + LLM) | 2.7 users, co-located | 20 users, ASR on its own GPU | ≈ 7.4× | `p7c-speech-coloc-recheck`, `p7d-speech-split-recheck` |

Key finding: batch-1 decode was already within 1.5× of the memory-bandwidth roofline, so almost all of the 478× came
from queueing and scheduling (letting requests join running work), not from faster kernels. INT4 *reduced* capacity
(≈ 0.57×) on the T4, and on two GPUs tensor parallelism beat INT4 replicas 2.8×.

## Contents of this submission
```
report/                 the project report: report.pdf, report.html (self-contained), report.md (source),
                        figures/ (generated from results/), build.py
src/llmserve/           the Python package (CLI: `llmserve`), see the code map below
tests/                  pytest suite (626 tests; runs on a fake backend, no GPU or model needed)
configs/                experiment definitions: experiments/p1…p7/*.yaml, backends/, models/, prompt.yaml
results/                raw measurements of every run (119 experiment folders) + runs_index.csv + traces/
                        (the saved request-arrival traces every configuration was measured on)
platforms/kaggle/       Kaggle T4 setup scripts and the batch files that ran every GPU session
docs/SPEC.md            requirements: metrics, SLO, workload, measurement protocol
docs/ARCHITECTURE.md    design: one HTTP API for every backend, backend-agnostic load generator, data formats
docs/DECISIONS.md       architecture decision records (ADR-001 …)
docs/analysis/          per-phase analysis notes (P3–P7), evidence scripts and their saved output
docs/notes/             per-phase planning notes, with the predictions written before each GPU session
requirements/           pinned dependencies (Mac dev machine, CUDA/Kaggle, vLLM, HTA)
Makefile, pyproject.toml
```
Not included (too large or regenerable): the FLEURS data and tokenizers (`make workload` downloads them), model
weights, raw PyTorch profiler traces (their HTA summaries are in `results/<exp>/<run>/hta/`) and the virtual
environment.

## Code map
| Area | Modules |
|---|---|
| Command-line entry point | `cli.py`: `run`, `sweep`, `replay`, `roofs`, `analyze`, `figures`, `serve`, … (`llmserve --help`) |
| Experiment runner and configs | `runner.py`, `config.py`, `schema.py` (JSON schemas of every result file) |
| Workload | `workload/fleurs.py` (FLEURS en→hi manifests), `workload/traces.py` (seeded open-loop Poisson traces), `prompts.py` |
| Backends (one shared HTTP API) | `backends/api.py`, `hf_sequential.py`, `hf_batched.py`, `vllm_launcher.py`, `fake.py` (for tests) |
| Load generator | `loadgen/client.py` (asyncio/aiohttp, open loop), `loadgen/client_httpx.py` (A/B alternative) |
| Metrics and capacity | `analysis/metrics.py` (TTFT, TPOT, E2E), `analysis/capacity.py` (capacity search), `analysis/replay.py` (trace replay for one-at-a-time backends), `analysis/aggregate.py` |
| Roofline and models | `profiling/roofs.py` (bandwidth and matmul microbenchmarks), `analysis/roofline.py`, `analysis/roofline_phases.py`, `analysis/batchsim.py` (batching simulator used for predictions), `analysis/cards.py` (per-card sustained clocks) |
| Profiling | `profiling/window.py`, `profiling/aligned.py` (PyTorch profiler windows), `profiling/trace_analysis.py` (HTA), `profiling/batchbench.py`, `profiling/allreduce.py` (NCCL), `profiling/asrbench.py` |
| Telemetry | `telemetry/gpu.py` (clock, power, temperature, throttle reasons → `gpu.csv`) |
| Speech | `asr/server.py` (Whisper server), `gateway/app.py` (speech gateway and replica load balancer), `analysis/speech.py` |
| Quality | `eval/quality.py` (chrF++, BLEU, WER) |
| Report | `analysis/figures.py`, `analysis/figure_specs.py`, `analysis/citations.py`, `report_build.py`, `kaggle_merge.py` |

Experiment IDs start with the project phase that produced them:

| Prefix | Phase | Report section |
|---|---|---|
| `p2-` | Measurement harness, dev runs on the laptop | §5.1 |
| `p3-` | GPU baseline, roofs, profiling | §2, §5.2 |
| `p4-` | O1: own request batching | §4.2 |
| `p5-`, `p5b-`, `p5c-` | O2/O3: vLLM, prefix caching, chunked prefill, INT4 | §4.3–4.6 |
| `p6-`, `p6a-`, `p6b-` | Load-generator checks, speech front-end | §4.8 |
| `p7a-` | One-card waterfall on a single card (the headline numbers) | §5.3, §6.1 |
| `p7b-`…`p7e-` | Two GPUs: LLM-L with TP=2, replicas, speech placement | §4.7, §4.8 |

## Quick start for evaluation
Needs Python 3.11 and [`uv`](https://docs.astral.sh/uv/); no GPU, model or dataset for these steps. Developed on an
Apple M1 (macOS 13); any Python 3.11 machine works for the steps below.

```bash
make setup
```
```bash
make check
```
```bash
make figures
```
```bash
make report
```
- `make setup` creates `.venv` with the pinned dependencies and installs `llmserve` (a few minutes).
- `make check` runs `ruff` and the test suite (3–5 min).
- `make figures` rebuilds every figure in `report/figures/` from `results/` only (~15 s).
- `make report` rebuilds `report/report.html` (and the PDF if Chrome is installed) and checks that every run and
  experiment ID the report cites exists under `results/`.

Without `make`:
`uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements/mac.txt -r requirements/dev.txt && uv pip install --python .venv/bin/python --no-deps -r requirements/hta.txt && uv pip install --python .venv/bin/python -e .`

To build the workload (downloads ~1.3 MB of FLEURS TSVs and three tokenizers; the Llama tokenizer needs Hugging Face
access) and generate a trace:

```bash
make workload
```
```bash
.venv/bin/llmserve make-trace --mode text --rate 0.5 --n 300 --seed 1
```

## Reproducing results in detail
The report is [`report/report.md`](report/report.md), built to [`report/report.html`](report/report.html) (one
self-contained file) and [`report/report.pdf`](report/report.pdf). Every number in it cites a run or experiment under
`results/`. There are four levels of reproduction, from cheapest to most expensive (SPEC §9.5):

### Level 1. Clean copy → environment (M1 or any Python 3.11 machine with `uv`, a few minutes)
```bash
cd capstone-llm-serving-submission   # or unzip / clone the submission
```
```bash
make setup
```
```bash
make check
```
`make check` runs `ruff` and the default `pytest` suite (fake backend, no model, 3–5 min on the M1). Levels 1–3 need no GPU, model weights or dataset download.

### Level 2. Figures from the committed results (no GPU, ~15 s)
```bash
make figures
```
This rebuilds every figure in `report/figures/` from `results/` only (F1–F8, Fq, plus per-phase F2s, the secondary
F5s, the head-of-line plots and the per-phase rooflines R3–R7b, `analysis/roofline_phases.py`). It also writes `report/figures/index.json`: which experiments each figure drew, and
the values in F5, F6, F7 and Fq. The figures are defined by experiment IDs in
`src/llmserve/analysis/figure_specs.py`. A logged run from a fresh clone is in
[`docs/notes/P8-fresh-clone.log`](docs/notes/P8-fresh-clone.log).

### Level 3. The report and the numbers behind it (no GPU)
```bash
make report
```
This writes `report/report.html` with the figures embedded. If Google Chrome (or Edge/Chromium) is installed, it also
prints `report/report.pdf` with headless Chrome and reports the main-text page count (informational: SPEC §9.4 sets no page limit). Without
Chrome, open the HTML and print it. It then runs `llmserve check-citations report/report.md`: every run ID and
experiment ID the report cites must exist under `results/` and in `results/runs_index.csv`, or it exits non-zero.

Each phase's analysis note in `docs/analysis/` has an evidence script. The script recomputes the note's derived
numbers from `results/` and prints them; the committed `*-evidence.txt` is its output:

| Note | Script → evidence | Needs |
|---|---|---|
| `P3-baseline.md` | `p3_evidence.py` → `P3-baseline-evidence.txt` | `make workload` first (FLEURS manifests: ~1.3 MB of TSVs and the tokenizers; Llama tokenizer access on Hugging Face) |
| `P4-batching.md` | `p4_evidence.py` → `P4-batching-evidence.txt` | `make workload` first |
| `P5-engine-quant.md` | `p5_evidence.py` → `P5-engine-quant-evidence.txt` | nothing |
| `P6-speech.md` | `p6_speech.py`, `p6_recheck.py` → `P6-speech-evidence.txt`, `P6-recheck-evidence.txt` | §9 needs the p6b profiler traces |
| `P7-multigpu.md` | `p7_multigpu.py`, `p7_lb_hop.py` → `P7-multigpu-evidence.txt`, `P7-lb-hop-evidence.txt` | §6b needs the p7e profiler traces |

Run one with `.venv/bin/python docs/analysis/<script>.py > /tmp/out.txt` and diff the output against the committed
evidence.
- **Profiler traces are not committed** because of their size (`results/*/*/traces/` is gitignored). The HTA
  summaries derived from them are committed (`results/<exp>/<run>/hta/*.csv`), and F6 and the notes use those.
- The few evidence sections that read raw traces (P6 §9, P7 §6b) print a note that the traces are not present and
  skip themselves on a fresh clone.
- Every Kaggle batch writes its profiler traces to `<batch>-traces.zip`, one of the student's Kaggle outputs. Unzip it
  at the repo root to restore `results/<exp>/<run>/traces/`:

  | Traces | Batch zip | Committed outputs derived from them |
  |---|---|---|
  | `p3-baseline-profile` | `p3a-traces.zip` (HTA ran on Kaggle inside the batch; no local copy) | `hta/*.csv` (F6) |
  | `p4-o1-dyn16-profile` | `p4b-traces.zip` | `hta/*.csv` (F6), `hta/step_breakdown.csv` |
  | `p5b-*-profile`, `p5c-*-profile*` | `p5b-traces.zip`, `p5c-traces.zip` | `hta/*.csv` (F6), `hta/forward_breakdown.csv` |
  | `p6b-speech-profile` | `p6b-traces.zip` | P6 evidence §9 (H7 busy times) |
  | `p7c-speech-*-profile` | `p7c-traces.zip` | `hta/*` of those runs |
  | `p7e-l-fp16tp2-profile-r1` (rank 0) | `p7e-traces.zip` | `hta/comm_share.json`, `hta/forward_breakdown.csv`, P7 evidence §6b |
- `docs/analysis/p6_client_ab.py` is a measurement script (M1, fake backend), not an evidence printer: `run`
  re-measures the client A/B and `compare` prints it.

### Level 4. Re-running an experiment on a GPU (Kaggle T4)
All reported GPU numbers come from Kaggle T4s (ADR-003). The full procedure is in
[`platforms/kaggle/README.md`](platforms/kaggle/README.md). In short:
1. Every experiment is a YAML file under `configs/experiments/<phase>/`, with its traces committed under
   `results/traces/`. Every Kaggle session was a batch file under `platforms/kaggle/batches/` listing `llmserve`
   commands (`run`, `sweep`, `replay`, `roofs --sustained`, `allreduce`, `analyze`).
2. On the Mac: commit, then run `make kaggle-bundle` (this needs the project's git repository; this submission copy has no `.git`) and upload `dist/llmserve.bundle` as a private Kaggle Dataset.
3. On Kaggle: open a "GPU T4 x1" or "GPU T4 x2" notebook with Internet on and the `HF_TOKEN` secret (Llama models
   are gated). Run the one-cell driver from `platforms/kaggle/README.md` with the batch name. It writes `<batch>.zip`
   (results) and `<batch>-traces.zip` (profiler traces) to `/kaggle/working`.
4. Back on the Mac: `make kaggle-merge ZIP=/absolute/path/<batch>.zip` adds the new run directories and index rows
   (it never overwrites). Then run `llmserve analyze <exp_id>`, `make figures` and `make report`.

**Expect different absolute numbers.** Kaggle hands out different physical T4s. All are power-capped at 70 W, and
their busy clocks differed by up to ~2× (SPEC §7.2 v1.7). vLLM capacities track that clock; the memory-bound
baseline does not. So compare a re-run with the published one through the same-session ratios (F5) and the
sustained clock that `llmserve roofs --sustained` records, not through absolute users.

## Where things are in `results/`
- `results/<exp_id>/<run_id>/`:
  - `meta.json`: config, git commit, GPU UUIDs, library versions;
  - `requests.jsonl`: one record per request;
  - `summary.json`, `quality.json`, `server.log`, `hta/`;
  - `gpu.csv`: telemetry.
- `results/<exp_id>/sweep.json`, `replay.json`, `aggregate.json`: capacity searches and trace replays.
- `results/runs_index.csv`: one row per run, append-only. Every run directory has a row; one failed P7 run is
  marked FAILED there.
