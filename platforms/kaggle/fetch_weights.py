"""Download the weights (and tokenizer) a model config names, at its pinned revision, into the HF cache.

    python platforms/kaggle/fetch_weights.py configs/models/llm_s_int4.yaml [...]

setup.sh fetches LLM-S FP16 only; a batch that serves another checkpoint (P5: the INT4 AWQ one) names it here so that
the download happens before the first (timed, health-checked) server start. P6: also the Whisper ASR model (its slow
tokenizer needs ``merges.txt``, which the other patterns miss). Prints nothing secret."""

import sys
import time

from huggingface_hub import snapshot_download

from llmserve import config

for path in sys.argv[1:]:
    m = config.load_model(path)
    t0 = time.time()
    p = snapshot_download(m.id, revision=m.revision,
                          allow_patterns=["*.json", "*.safetensors", "tokenizer*", "merges.txt"])
    print(f"weights {m.id}@{m.revision} in {time.time() - t0:.0f} s -> {p}")
    if m.tokenizer and m.tokenizer != m.id:
        p = snapshot_download(m.tokenizer, revision=m.tokenizer_revision, allow_patterns=["*.json", "tokenizer*"])
        print(f"tokenizer {m.tokenizer}@{m.tokenizer_revision} -> {p}")
