# Kaggle (NVIDIA T4) workflow

All reported GPU numbers come from Kaggle notebooks (ADR-003). The repo has **no git remote**, so the code travels
as a **git bundle** uploaded as a *private* Kaggle Dataset. A bundle is the whole repository in one file: cloning it
on Kaggle keeps the exact commit SHA, so every `meta.json` records which code produced it. No token or push is
needed. Experiments run as **batches** (P3-AC1, below); the P2 smoke test (P2-AC9) is kept at the end of this page.

## Experiment batches (P3+): one cell per batch
A batch file (`platforms/kaggle/batches/<name>.txt`) lists `llmserve` commands, one per line (a line starting with
`!` is a shell command). `run_batch.sh` sets up the environment (`setup.sh`), runs every line in order (a failing
line is logged and the batch goes on), then zips everything new under `results/` to `/kaggle/working/<name>.zip`.
Profiler traces go to a separate `<name>-traces.zip`, which is never committed.

On the Mac:
1. Commit everything, then `make kaggle-bundle` and upload `dist/llmserve.bundle` as a **new version** of the
   private dataset `llmserve-src` (Datasets → llmserve-src → New Version).

On Kaggle (one-time: the secret `HF_TOKEN` exists and your HF account has access to `meta-llama/Llama-3.2-3B-Instruct`):
2. Open the notebook. Session options: **Accelerator = GPU T4 x1** (P3–P6) or **GPU T4 x2** (P7 batches `p7*`),
   **Internet = On**. *Add-ons → Secrets*: tick
   `HF_TOKEN` for this notebook. *Add Input*: `llmserve-src` (check that it is the latest version).
3. Put this in one cell (replace `p3a` with the batch name):
   ```bash
   %%bash
   set -e
   cd /kaggle/working
   B=""
   while IFS= read -r f; do
     case "$(head -c 15 "$f")" in "# v2 git bundle"|"# v3 git bundle") B="$f"; break;; esac
   done < <(find /kaggle/input -type f)
   [ -n "$B" ] || { echo "No git bundle under /kaggle/input (Add Input?)"; exit 1; }
   rm -rf capstone-llm-serving && git clone -q "$B" capstone-llm-serving
   cd capstone-llm-serving && git log --oneline -1
   export KAGGLE_ACCOUNT=""   # P7 (ADR-014): which Kaggle account runs this batch; recorded in the env log
   bash platforms/kaggle/run_batch.sh platforms/kaggle/batches/p3a.txt
   ```
4. **Long batches (more than ~1 h): use Save Version → "Save & Run All (Commit)"** instead of running the cell
   interactively. A commit run keeps going in the background with the browser closed (≤ 12 h) and keeps the
   attached secret. The zips appear under the version's *Output* tab when it finishes. For an interactive run,
   keep the tab open.
5. Download `<name>.zip` (and `<name>-traces.zip` only if asked). Note the GPU time used (*Settings → Accelerator
   quota*) and tell the development session. Stop the session if it is interactive.

Back on the Mac (development session):
6. `make kaggle-merge ZIP=~/Downloads/<name>.zip`: adds new files, skips identical ones, refuses to overwrite
   anything different (reported as conflicts), merges `results/runs_index.csv` row by row, and validates every new
   run directory.

## One-time setup (student)
1. Kaggle account with **phone verification** (needed for GPUs and internet in notebooks).
2. Later phases only (P3+): add the Hugging Face token as a Kaggle Secret named `HF_TOKEN` (Notebook → Add-ons →
   Secrets). Never paste it into a cell or a file.

## P2 smoke test (~15 min wall clock, < 0.25 GPU-h)
On the Mac:
1. Make sure everything is committed (`git status` clean), then build the bundle:
   ```bash
   make kaggle-bundle          # writes dist/llmserve.bundle (gitignored)
   ```
2. kaggle.com → **Datasets → New Dataset**: upload `dist/llmserve.bundle`, title `llmserve-src`, visibility
   **Private**. (For a later update: open the dataset → *New Version* → upload the new bundle.)

On Kaggle:
3. **Code → New Notebook.** Right panel → *Session options*: **Accelerator = GPU T4 x1**, **Internet = On**.
4. *Add Input* → *Your Datasets* → `llmserve-src`.
5. Run this as the first cell (one cell does everything):
   ```bash
   %%bash
   set -e
   cd /kaggle/working
   # find the bundle by its first bytes (Kaggle may rename or nest uploaded files): "# v2 git bundle" (or v3)
   B=""
   while IFS= read -r f; do
     case "$(head -c 15 "$f")" in "# v2 git bundle"|"# v3 git bundle") B="$f"; break;; esac
   done < <(find /kaggle/input -type f)
   if [ -z "$B" ]; then echo "No git bundle under /kaggle/input. Is the dataset added (Add Input)? Contents:"; \
     find /kaggle/input -maxdepth 4 | head -50; exit 1; fi
   echo "bundle: $B"
   rm -rf capstone-llm-serving
   git clone -q "$B" capstone-llm-serving
   cd capstone-llm-serving && git log --oneline -1
   bash platforms/kaggle/smoke.sh
   ```
   The script prints `nvidia-smi` and Kaggle's own torch, then builds a **Python 3.11 venv** (`uv`; Kaggle's system
   Python is 3.13, but ARCH §6 fixes 3.11) with **torch 2.5.1+cu121** (the same torch release as on the Mac) and the
   pinned harness (`requirements/cuda.txt`). It checks CUDA and an FP16 matmul from that venv, runs the default test
   suite, builds the FLEURS test manifest, runs `configs/experiments/p2/kaggle_smoke_fake.yaml` (fake backend,
   3 repeats) and zips the results. Expect ~3–5 min of downloads before the tests start.
6. Right panel → *Output* → download **`p2-kaggle-smoke.zip`**. Then **stop the session** (Run → Stop session),
   so it doesn't burn GPU quota.
7. Note the GPU time used (Kaggle → *Settings → Accelerator quota*) and tell the development session.

Back on the Mac (development session):
8. Unzip into the repo root: it adds `results/p2-kaggle-smoke/<run_id>/…` and `results/p2-kaggle-smoke-env.txt`.
   The zip's `results/runs_index.csv` is Kaggle's copy; its new rows are merged into ours (never overwrite).
9. `llmserve validate results/p2-kaggle-smoke/<run_id>` for each run, then commit.

## What the smoke test proves
- `nvidia-smi` sees a T4, and torch sees CUDA (device name and compute capability 7.5 are in the env file).
- The repo installs on Kaggle's Python with pinned harness dependencies (`requirements/cuda.txt`).
- One full run works end to end on the Kaggle machine: server process, open-loop loadgen, **NVML telemetry**
  (`gpu.csv` source `nvml`), quality, schema validation.

## Notes and limits
- Kaggle: ≤ 12 h per session, ~30 GPU-h per week (resets Saturday). Save everything under `/kaggle/working`.
- `requirements/cuda.txt` pins torch 2.5.1+cu121 and the harness, installed into a project-local Python 3.11 venv;
  Kaggle's preinstalled Python 3.13 / torch are not used for runs (their versions are recorded in the env file). The
  vLLM pin is added once a vLLM release is verified on the T4 (sm75, FP16), before P5 (ARCH §6, §8).
