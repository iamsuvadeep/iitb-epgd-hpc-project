"""Smoke test (ARCH §7, marker `smoke`, opt-in): the real `hf_sequential` server with the dev model, 20 requests.

Run with `.venv/bin/pytest -m smoke tests/test_smoke_dev.py` (needs the dev model in the HF cache, ~1 GB; on the
M1 it uses MPS). Requests use max_tokens = 16 so the test takes about a minute; the reported runs use 256 (SPEC §4.3).
Checks P2-AC2: model loaded and warm before /health is 200, OpenAI-style SSE streamed per token, one request at a
time in arrival order (FIFO), /stats counters.
"""

import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from llmserve import config, prompts
from llmserve.loadgen import client

pytestmark = pytest.mark.smoke
REPO = Path(__file__).resolve().parents[1]
N = 20


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    port = free_port()
    log = tmp_path_factory.mktemp("smoke") / "server.log"
    p = subprocess.Popen([sys.executable, "-u", "-m", "llmserve.cli", "serve", "--config",
                          "configs/backends/hf_sequential_dev.yaml", "--port", str(port)],
                         cwd=REPO, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    t0 = time.time()
    while time.time() - t0 < 300:
        assert p.poll() is None, log.read_text()[-2000:]
        try:
            if httpx.get(base + "/health", timeout=2).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    else:
        pytest.fail("server not healthy in 300 s")
    yield base, log
    p.terminate()
    p.wait(timeout=30)


def test_dev_model_serves_20_requests_fifo_streaming(server):
    base, log = server
    health = httpx.get(base + "/health").json()
    model = config.load_model(REPO / "configs/models/dev.yaml")
    assert health == {"status": "ok", "model": model.id}
    assert "warm-up" in log.read_text()  # /health turned 200 only after the warm-up generation

    p = prompts.default_prompt(REPO)
    sents = ["The market opens at nine.", "Rain is expected tomorrow.", "She reads a book every week.",
             "The train was late again.", "We planted trees in the park."]
    rows = [{"i": i, "t_offset_s": 0.002 * i, "sample_id": f"s{i}"} for i in range(N)]  # all queued at once
    bodies = {f"s{i}": {**prompts.request_body(sents[i % 5], p, model.id), "max_tokens": 16} for i in range(N)}
    recs = client.run(base + "/v1/chat/completions", rows, bodies, timeout_s=600)

    assert all(r["status"] == "ok" for r in recs), [r["error"] for r in recs if r["status"] != "ok"]
    for r in recs:
        assert r["output_text"].strip()
        assert 2 <= len(r["chunk_times_ns"]) <= 16  # streamed in several chunks, at most one per token
    # FIFO, one at a time: requests finish in arrival order, and each starts after the previous one finished
    order = sorted(recs, key=lambda r: r["t_last_ns"])
    assert [r["i"] for r in order] == list(range(N))
    for a, b in zip(recs, recs[1:], strict=False):
        assert b["t_first_ns"] >= a["t_last_ns"] - 5_000_000  # 5 ms slack for the last chunk's delivery
    # deterministic greedy decoding: the same sentence gives the same output
    assert recs[0]["output_text"] == recs[5]["output_text"] == recs[10]["output_text"]

    stats = httpx.get(base + "/stats").json()
    assert stats["requests_done"] >= N and stats["queue_len"] == 0 and stats["active_batch_size"] == 0
    assert stats["padding_tokens"] == 0 and stats["load"]["device"] in ("mps", "cuda", "cpu")
    assert stats["gpu_memory"] is None or stats["gpu_memory"]["allocated_mb"] > 500  # ~0.92 GiB of FP16 weights
    print(json.dumps({"n": N, "load": stats["load"], "gpu_memory": stats["gpu_memory"]}, indent=1))
