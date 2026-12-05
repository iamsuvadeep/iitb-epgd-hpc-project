"""Shared HTTP API + fake backend (P2-AC1, ARCH §3.3)."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from llmserve.backends import api, fake
from llmserve.config import FakeBackendConfig

MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "hello"}]


def cfg(**kw):
    d = {"name": "fake", "port": 8100, "prefill_ms": 20, "per_token_ms": 5, "output_tokens": 6}
    d.update(kw)
    return FakeBackendConfig(**d)


def body(**kw):
    d = {"model": "fake", "messages": MSGS, "max_tokens": 256, "temperature": 0, "stream": True}
    d.update(kw)
    return d


def sse_events(resp):
    """Parse an SSE body into a list of JSON objects (and the literal '[DONE]')."""
    out = []
    for line in resp.iter_lines():
        if not line:
            continue
        assert line.startswith("data: "), line
        payload = line[len("data: "):]
        out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


@pytest.fixture
def client():
    with TestClient(api.create_app(fake.FakeEngine(cfg()))) as c:
        yield c


def test_health_and_stats(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model"] == "fake"
    s = client.get("/stats").json()
    for key in ("queue_len", "active_batch_size", "batches_run", "padding_tokens", "gpu_memory"):
        assert key in s
    assert s["queue_len"] == 0 and s["active_batch_size"] == 0 and s["padding_tokens"] == 0


def test_health_is_503_before_engine_is_ready():
    eng = fake.FakeEngine(cfg())
    assert eng.ready is False
    c = TestClient(api.create_app(eng))  # no context manager -> no lifespan -> not ready
    assert c.get("/health").status_code == 503


def test_sse_stream_matches_openai_vllm_shape(client):
    with client.stream("POST", "/v1/chat/completions", json=body()) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        ev = sse_events(r)
    assert ev[-1] == "[DONE]"
    chunks = ev[:-1]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}  # role-only, no content
    content = [c["choices"][0]["delta"]["content"] for c in chunks[1:-1]]
    assert content == [" ok"] * 6
    assert chunks[-1]["choices"][0]["delta"] == {} and chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_max_tokens_truncates_with_length_finish(client):
    with client.stream("POST", "/v1/chat/completions", json=body(max_tokens=2)) as r:
        ev = sse_events(r)
    assert [c["choices"][0]["delta"].get("content") for c in ev[1:-2]] == [" ok", " ok"]
    assert ev[-2]["choices"][0]["finish_reason"] == "length"


def test_non_streaming_response(client):
    r = client.post("/v1/chat/completions", json=body(stream=False))
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == " ok" * 6


def test_rejects_sampling_and_wrong_model(client):
    assert client.post("/v1/chat/completions", json=body(temperature=0.7)).status_code == 400
    assert client.post("/v1/chat/completions", json=body(model="gpt")).status_code == 404
    assert client.post("/v1/chat/completions", json={"model": "fake"}).status_code == 422


def test_fake_service_time_formula():
    c = cfg(prefill_ms=50, per_token_ms=20, output_tokens=32)
    assert fake.service_time_s(c) == pytest.approx(0.050 + 31 * 0.020)
    assert fake.service_time_s(c, max_tokens=1) == pytest.approx(0.050)


def test_fake_timing_and_fifo_one_at_a_time():
    """Two requests sent together: the second starts only after the first finishes (sequential, FIFO), and token
    times follow prefill + (j - 1) * per_token from the start of each job."""
    import threading

    c = cfg(prefill_ms=40, per_token_ms=10, output_tokens=5)  # S = 40 + 4*10 = 80 ms
    s = fake.service_time_s(c)
    results = {}
    with TestClient(api.create_app(fake.FakeEngine(c))) as client:
        def go(name):
            t0 = time.perf_counter()
            times = []
            with client.stream("POST", "/v1/chat/completions", json=body()) as r:
                for line in r.iter_lines():
                    if line.startswith("data: {") and '"content": " ok"' in line:
                        times.append(time.perf_counter() - t0)
            results[name] = times

        t1 = threading.Thread(target=go, args=("a",))
        t1.start()
        time.sleep(0.01)  # make "a" arrive first
        t2 = threading.Thread(target=go, args=("b",))
        t2.start()
        t1.join()
        t2.join()
        stats = client.get("/stats").json()
    a, b = results["a"], results["b"]
    assert len(a) == len(b) == 5
    assert a[0] == pytest.approx(0.040, abs=0.025)  # TTFT ~ prefill
    assert a[-1] == pytest.approx(s, abs=0.03)  # E2E ~ S
    assert b[0] >= a[-1] - 0.011  # b's first token only after a finished (b arrived 10 ms after a)
    assert b[-1] == pytest.approx(2 * s - 0.010, abs=0.04)
    assert stats["requests_done"] == 2 and stats["batches_run"] == 2


def test_cancelled_queued_job_is_skipped():
    import asyncio

    async def main():
        eng = fake.FakeEngine(cfg(prefill_ms=30, per_token_ms=1, output_tokens=2))
        await eng.start()
        j1, j2, j3 = (api.Job(messages=MSGS, max_tokens=256) for _ in range(3))
        for j in (j1, j2, j3):
            eng.submit(j)
        j2.cancelled = True
        got = [[t async for t in api._drain(j)] for j in (j1, j3)]
        await eng.stop()
        return eng, got

    eng, got = asyncio.run(main())
    assert got == [[" ok", " ok"], [" ok", " ok"]]
    assert eng.requests_cancelled == 1 and eng.requests_done == 2
