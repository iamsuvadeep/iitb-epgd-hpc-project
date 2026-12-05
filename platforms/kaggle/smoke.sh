#!/usr/bin/env bash
# P2-AC9 Kaggle smoke test. Run from a Kaggle notebook cell (GPU T4, internet ON), inside the cloned repo:
#   !bash platforms/kaggle/smoke.sh
# It records the GPU and Kaggle's own torch/CUDA, creates a Python 3.11 venv (ARCH 6) with torch 2.5.1+cu121 and the
# pinned harness (requirements/cuda.txt), checks CUDA from that venv, runs the default test suite, builds the FLEURS
# test manifest, runs one fake-backend experiment (3 repeats) and zips the results to /kaggle/working/p2-kaggle-smoke.zip.
# No secrets are needed (the fake backend needs no model).
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=/kaggle/working
ENV_TXT=results/p2-kaggle-smoke-env.txt
mkdir -p results
{
  echo "== date";            date -u +%Y-%m-%dT%H:%M:%SZ
  echo "== git";             git rev-parse HEAD; git status --short | head -5
  echo "== nvidia-smi";      nvidia-smi
  echo "== nvidia-smi -L";   nvidia-smi -L
  echo "== kaggle system python"; python --version
  echo "== kaggle system torch";   python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())" || true
} 2>&1 | tee "$ENV_TXT"

echo "== Python 3.11 venv (uv) + pinned requirements (torch 2.5.1+cu121, harness)"
pip install -q uv
uv venv -q --python 3.11 .venv
uv pip install -q --python .venv/bin/python --index-strategy unsafe-best-match -r requirements/cuda.txt
uv pip install -q --python .venv/bin/python --no-deps -e .
export PATH="$PWD/.venv/bin:$PATH"
{
  echo "== venv python";  python --version
  echo "== venv torch";   python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), 'devices', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], 'capability', torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)"
  echo "== venv fp16 matmul on GPU"; python -c "import torch; a=torch.randn(1024,1024,device='cuda',dtype=torch.float16); torch.cuda.synchronize(); print('ok', (a@a).float().abs().mean().item() > 0)"
  echo "== pip freeze (key)"; uv pip freeze --python .venv/bin/python | grep -iE "^(torch|transformers|fastapi|uvicorn|httpx|sacrebleu|jiwer|nvidia-ml-py|numpy|pydantic)=="
} 2>&1 | tee -a "$ENV_TXT"
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 'CUDA not available in the venv')"

echo "== default test suite (recorded, not fatal)"
python -m pytest -q -p no:cacheprovider > results/p2-kaggle-smoke-pytest.txt 2>&1 || true
tail -3 results/p2-kaggle-smoke-pytest.txt | tee -a "$ENV_TXT"

echo "== workload (FLEURS TSVs at the pinned revision; no tokenizers needed)"
llmserve build-workload --split test --no-tokens | tee -a "$ENV_TXT"

echo "== one fake-backend experiment (3 repeats, fresh server each)"
llmserve run --config configs/experiments/p2/kaggle_smoke_fake.yaml 2>&1 | tee -a "$ENV_TXT"

rm -f "$OUT/p2-kaggle-smoke.zip"
zip -qr "$OUT/p2-kaggle-smoke.zip" results/p2-kaggle-smoke results/runs_index.csv "$ENV_TXT" \
  results/p2-kaggle-smoke-pytest.txt
echo "== done: download $OUT/p2-kaggle-smoke.zip (Output panel, right side)"
