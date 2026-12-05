#!/usr/bin/env bash
# Kaggle environment for P3+ batches (P3-AC1). Sourced by run_batch.sh; safe to re-run.
#   - records the GPU and Kaggle's own Python/torch;
#   - Python 3.11 venv (ARCH 6) with torch 2.5.1+cu121 + the pinned harness (requirements/cuda.txt) and HTA
#     (requirements/hta.txt, installed --no-deps: HTA's jupyterlab requirement is not needed at runtime);
#   - HF_TOKEN from Kaggle Secrets into the environment (never printed, never written to a file);
#   - FLEURS manifests (test + dev, the v1.6 load pool) and, for '# needs-audio' batches (P6), test + dev audio;
#   - LLM-S weights at the pinned revision into the HF cache (outside /kaggle/working, so not in the output).
set -euo pipefail
set +x  # never trace: the token is in the environment
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
ENV_TXT=${ENV_TXT:-results/kaggle-env.txt}
mkdir -p "$(dirname "$ENV_TXT")"
{
  echo "== date";            date -u +%Y-%m-%dT%H:%M:%SZ
  echo "== git";             git rev-parse HEAD; git status --short | head -5
  echo "== nvidia-smi";      nvidia-smi
  echo "== nvidia-smi -L";   nvidia-smi -L
  echo "== kaggle system python"; python --version
  echo "== kaggle account (KAGGLE_ACCOUNT, set by the student in the cell; ADR-014)"; echo "${KAGGLE_ACCOUNT:-not recorded}"
  # P7: 8B weights (16 GB FP16 + 5.7 GB INT4) and TP=2 worker processes: disk, host RAM and /dev/shm (NCCL) headroom
  echo "== disk (df -h)";    df -h / /kaggle/working /tmp /dev/shm 2>/dev/null || df -h
  echo "== host memory";     free -g 2>/dev/null || true
  echo "== HF cache";        echo "${HF_HOME:-$HOME/.cache/huggingface}"
} 2>&1 | tee "$ENV_TXT"

if [ -z "${HF_TOKEN:-}" ]; then
  HF_TOKEN=$(python - <<'PY' 2>/dev/null || true
try:
    from kaggle_secrets import UserSecretsClient
    print(UserSecretsClient().get_secret("HF_TOKEN"))
except Exception:
    pass
PY
)
  export HF_TOKEN
fi
if [ -n "${HF_TOKEN:-}" ]; then echo "HF_TOKEN: present (from Kaggle Secrets)"; else echo "HF_TOKEN: MISSING"; fi

if [ ! -x .venv/bin/python ]; then
  echo "== Python 3.11 venv (uv) + pinned requirements"
  pip install -q uv
  uv venv -q --python 3.11 .venv
  uv pip install -q --python .venv/bin/python --index-strategy unsafe-best-match -r requirements/cuda.txt
  uv pip install -q --python .venv/bin/python --no-deps -r requirements/hta.txt
  uv pip install -q --python .venv/bin/python --no-deps -e .
fi
# vLLM's own venv (P5, ARCH 6 v1.5): the vLLM server process only. Skipped when SKIP_VLLM=1 (P3/P4 batches).
if [ "${SKIP_VLLM:-0}" != "1" ] && grep -qs "^# needs-vllm" "${BATCH:-/dev/null}" && [ ! -x .venv-vllm/bin/python ]; then
  echo "== vLLM venv (uv): requirements/vllm.txt"
  uv venv -q --python 3.11 .venv-vllm
  uv pip install -q --python .venv-vllm/bin/python -r requirements/vllm.txt
fi
if [ -x .venv-vllm/bin/python ]; then
  { echo "== vLLM venv freeze (full)"; uv pip freeze --python .venv-vllm/bin/python; } 2>&1 | tee -a "$ENV_TXT"
fi
export PATH="$PWD/.venv/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
{
  echo "== venv python";  python --version
  echo "== venv torch";   python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), 'devices', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], 'capability', torch.cuda.get_device_capability(0))"
  echo "== pip freeze (key)"; uv pip freeze --python .venv/bin/python | grep -iE "^(torch|transformers|tokenizers|fastapi|uvicorn|httpx|sacrebleu|nvidia-ml-py|numpy|pandas|holistictraceanalysis)=="
} 2>&1 | tee -a "$ENV_TXT"
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'CUDA not available in the venv')"

[ -f data/manifests/fleurs_en_hi_test.jsonl ] || llmserve build-workload --split test --no-tokens | tail -2
[ -f data/manifests/fleurs_en_hi_dev.jsonl ] || llmserve build-workload --split dev --no-tokens | tail -2
# v1.6 text load pool (SPEC 4.1): rebuilt from the pinned TSVs; --no-tokens keeps the committed stats (and its
# representativeness check) when the content sha matches, and fails otherwise
[ -f data/manifests/fleurs_en_load.jsonl ] || llmserve build-workload --split load --no-tokens | tail -3
# P6 speech batches (a "# needs-audio" line in the batch file): the English audio of test (the speech traces) and dev
# (back_to_back warm-up), extracted from the pinned FLEURS tarballs into data/audio/ (outside the results, never committed)
if grep -qs "^# needs-audio" "${BATCH:-/dev/null}"; then
  for split in test dev; do
    if [ -z "$(ls -A "data/audio/$split" 2>/dev/null | head -1)" ]; then
      echo "== FLEURS en_us $split audio"
      llmserve build-workload --split "$split" --audio --no-tokens | tail -2
    fi
  done
  echo "== audio files: test $(ls data/audio/test | wc -l), dev $(ls data/audio/dev | wc -l)" | tee -a "$ENV_TXT"
fi

if [ "${SKIP_WEIGHTS:-0}" != "1" ]; then
  echo "== LLM-S weights (pinned revision) -> HF cache"
  python - <<'PY' 2>&1 | tee -a "$ENV_TXT"
import time
from huggingface_hub import snapshot_download
from llmserve import config
m = config.load_model("configs/models/llm_s.yaml")
t0 = time.time()
p = snapshot_download(m.id, revision=m.revision, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
print(f"weights {m.id}@{m.revision} in {time.time() - t0:.0f} s -> {p}")
PY
fi
