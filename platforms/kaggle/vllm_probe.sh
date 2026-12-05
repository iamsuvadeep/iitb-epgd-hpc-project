#!/usr/bin/env bash
# vLLM compatibility probe on the T4 (P3 carry-forward "pin vLLM in requirements/cuda.txt once verified").
# Not an experiment: no numbers from it are reported. Own venv (.venv-vllm), so the measured stack is untouched.
# Installs vLLM 0.7.3 (the last release built on torch 2.5.1, the torch of this project), checks the import, then
# generates 8 greedy tokens with the ungated dev model in FP16 (sm75: no bf16, no FlashAttention-2), then (P4) the same
# with LLM-S (Llama-3.2-3B-Instruct FP16 at its pinned revision, gated: needs HF_TOKEN), which P5 serves.
# The log name is unique per run (P3 batches A and B both wrote vllm-probe.txt, a merge conflict).
set -uo pipefail
cd "$(dirname "$0")/../.."
OUTF=results/kaggle-logs/vllm-probe-$(date -u +%Y%m%dT%H%M%S).txt
mkdir -p results/kaggle-logs
{
  echo "== date"; date -u +%Y-%m-%dT%H:%M:%SZ
  uv venv -q --python 3.11 .venv-vllm
  # transformers pinned: an unpinned resolve picked transformers 5.x (batch A, results/kaggle-logs/vllm-probe.txt), which
  # needs torch >= 2.6 and dropped Tokenizer.all_special_tokens_extended that vLLM 0.7.3 calls. 4.49.0 is the release
  # current when vLLM 0.7.3 shipped (Feb 2025) and satisfies its transformers >= 4.48.2.
  # setuptools: triton 3.1.0 imports it at runtime and a uv venv has none (batch B, results/kaggle-logs/vllm-probe-p3b.txt).
  uv pip install -q --python .venv-vllm/bin/python "vllm==0.7.3" "transformers==4.49.0" setuptools
  echo "== resolved"; uv pip freeze --python .venv-vllm/bin/python | grep -iE "^(vllm|torch|transformers|tokenizers|xformers|triton|setuptools)=="
  .venv-vllm/bin/python - <<'PY'
import time, torch, vllm
print("vllm", vllm.__version__, "torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
from vllm import LLM, SamplingParams
t0 = time.time()
llm = LLM(model="Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775", dtype="float16",
          gpu_memory_utilization=0.4, max_model_len=1024, enforce_eager=True)
out = llm.generate(["Translate to Hindi: Good morning."], SamplingParams(temperature=0, max_tokens=8))
print("generated:", repr(out[0].outputs[0].text), f"({time.time() - t0:.0f} s incl. load)")
print("PROBE OK")
PY
  echo "== LLM-S (P4): Llama-3.2-3B-Instruct FP16 on vLLM"
  .venv-vllm/bin/python - <<'PY'
import gc, time, torch
from vllm import LLM, SamplingParams
t0 = time.time()
llm = LLM(model="meta-llama/Llama-3.2-3B-Instruct", revision="0cb88a4f764b7a12671c53f0838cd831a0843b95",
          dtype="float16", gpu_memory_utilization=0.85, max_model_len=2048, enforce_eager=True)
msgs = [{"role": "user", "content": "Translate to Hindi: Good morning."}]
out = llm.chat(msgs, SamplingParams(temperature=0, max_tokens=16, repetition_penalty=1.0))
print("generated:", repr(out[0].outputs[0].text), f"({time.time() - t0:.0f} s incl. load)")
print("LLM-S PROBE OK")
PY
} 2>&1 | tee "$OUTF"
