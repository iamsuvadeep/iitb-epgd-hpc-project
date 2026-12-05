"""Smoke test (marker `smoke`, opt-in): our batched decode loop (``HfBatchRunner``) on the real dev model.

Run with `.venv/bin/pytest -m smoke tests/test_smoke_batched.py` (dev model in the HF cache; MPS on the M1). On the
T4, `LLMSERVE_BATCHED_BACKEND=configs/backends/hf_batched_t4.yaml` runs the same checks with LLM-S (Kaggle batch A).
- **B = 1 equals ``generate``** token for token (same greedy decoding, same cache, same positions): the loop is the
  baseline's computation, not a different decoder.
- **B = 4 with left padding equals ``generate`` on the same left-padded batch**, every row streams text equal to the
  decode of its own ids, and finishes with stop or length.
- B = 4 vs B = 1: in FP16 the batched, padded matmuls round differently, so some rows differ (an ad-hoc check on
  the M1 found 1 of 4 rows identical in FP16 on MPS and 4 of 4 in FP32 on CPU, with our loop equal to the library's
  batched ``generate`` in both). The share is printed, not asserted (P4-AC5 measures it on the T4).
"""

import os
from pathlib import Path

import pytest

from llmserve import config, prompts
from llmserve.backends.hf_batched import HfBatchRunner

pytestmark = pytest.mark.smoke
REPO = Path(__file__).resolve().parents[1]
SENTENCES = ["The weather was pleasant, so we walked to the market.",
             "Scientists discovered a new species of frog in the rainforest last year.",
             "He said the train would arrive at noon.",
             "Many people visit the old city every summer to see its famous temples and gardens."]
MAX = 40


BACKEND = os.environ.get("LLMSERVE_BATCHED_BACKEND", "configs/backends/hf_batched_dev.yaml")


@pytest.fixture(scope="module")
def runner():
    cfg = config.load_backend(REPO / BACKEND)
    r = HfBatchRunner(cfg, config.load_model(REPO / cfg.model))
    r.load()
    return r


def msgs(s):
    return prompts.build_messages(s, prompts.default_prompt(REPO))


def test_batch_of_one_equals_generate(runner):
    import torch

    for s in SENTENCES:
        res = runner.generate([msgs(s)], [MAX])
        enc = runner.encode([msgs(s)]).to(runner.cfg.device)
        with torch.inference_mode():
            out = runner.model.generate(**enc, generation_config=runner.gen_cfg, max_new_tokens=MAX)
        ref = out[0, enc["input_ids"].shape[1]:].tolist()
        assert res["gen_ids"][0] == ref, s


def test_batch_of_four_streams_each_row(runner):
    texts: dict[int, str] = {}
    fin = {}
    batch = [msgs(s) for s in SENTENCES]
    res = runner.generate(batch, [MAX] * 4, emit=lambda r, t: texts.__setitem__(r, texts.get(r, "") + t),
                          on_finish=lambda r, why, n: fin.__setitem__(r, (why, n)))
    assert sorted(fin) == [0, 1, 2, 3] and all(w in ("stop", "length") for w, _ in fin.values())
    for r in range(4):
        assert texts.get(r, "") == runner.tok.decode(res["gen_ids"][r], skip_special_tokens=True)
        assert fin[r][1] == res["gen_lens"][r]
    assert len(set(res["prompt_lens"])) > 1  # the rows really were padded
    import torch

    enc = runner.encode(batch).to(runner.cfg.device)
    with torch.inference_mode():
        out = runner.model.generate(**enc, generation_config=runner.gen_cfg, max_new_tokens=MAX)
    ref = out[:, enc["input_ids"].shape[1]:].tolist()
    for r in range(4):  # generate pads finished rows; compare up to our row's own end
        assert res["gen_ids"][r] == ref[r][:len(res["gen_ids"][r])], r
    single = [runner.generate([b], [MAX])["gen_ids"][0] for b in batch]
    same = sum(a == b for a, b in zip(single, res["gen_ids"], strict=True))
    print(f"batched B=4 vs B=1: {same}/4 rows identical")


def test_batched_server_with_dev_model():
    """`llmserve serve` with hf_batched + dev model: 6 requests in a burst -> batches of <= 4, every stream ok, the
    streamed text re-tokenises to n_out, finish reasons recorded, waste counters in /stats."""
    import subprocess
    import sys
    import time

    import httpx

    from llmserve.loadgen import client
    from tests.test_loadgen import free_port

    port = free_port()
    p = subprocess.Popen([sys.executable, "-u", "-m", "llmserve.cli", "serve", "--config", BACKEND,
                          "--port", str(port)], cwd=REPO,
                         stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(600):
            try:
                if httpx.get(base + "/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        model = config.load_model(REPO / config.load_backend(REPO / BACKEND).model)
        rows = [{"i": k, "t_offset_s": 0.01 * k, "sample_id": f"s{k}"} for k in range(6)]
        bodies = {f"s{k}": {**prompts.request_body(SENTENCES[k % 4] + f" ({k})", prompts.default_prompt(REPO),
                                                   model.id), "max_tokens": 24} for k in range(6)}
        count, _ = prompts.output_token_counter(model)
        recs, _ = client.finalize(client.run(base + "/v1/chat/completions", rows, bodies, n_total=6, timeout_s=300),
                                  count)
        assert all(r["status"] == "ok" and r["finish_reason"] in ("stop", "length") for r in recs)
        st = httpx.get(base + "/stats").json()
        assert st["requests_done"] == 6 and max(int(k) for k in st["batch_size_hist"]) <= st["policy"]["max_batch"]
        assert st["computed_decode_tokens"] >= st["useful_decode_tokens"] > 0
    finally:
        p.terminate()
        p.wait(timeout=30)
