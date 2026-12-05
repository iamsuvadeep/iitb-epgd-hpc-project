"""Open-loop load generator (P2-AC3, ARCH §4)."""

import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pytest

from llmserve import schema
from llmserve.analysis import metrics
from llmserve.loadgen import client
from llmserve.workload import traces

MANIFEST = [{"sample_id": f"test-{k:06d}"} for k in range(265)]
BODY = {"model": "fake", "messages": [{"role": "user", "content": "x"}], "max_tokens": 256, "temperature": 0,
        "stream": True}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def trace(rate, n, seed=1):
    _, rows = traces.make_trace(MANIFEST, "ab" * 32, "text", rate, n, seed)
    return rows


def bodies(rows):
    return {r["sample_id"]: BODY for r in rows}


def lags_ms(records):
    return [v for v in map(metrics.send_lag_ms, records) if v is not None]


@pytest.fixture
def fake_server(tmp_path):
    """`llmserve serve` with the fake backend in its own OS process (ARCH §4)."""
    servers = []

    def start(prefill_ms, per_token_ms, output_tokens, extra=""):
        port = free_port()
        cfg = tmp_path / f"fake{port}.yaml"
        cfg.write_text(f"name: fake\nport: {port}\nprefill_ms: {prefill_ms}\nper_token_ms: {per_token_ms}\n"
                       f"output_tokens: {output_tokens}\n{extra}")
        root = Path(__file__).resolve().parents[1]
        p = subprocess.Popen([sys.executable, "-m", "llmserve.cli", "serve", "--config", str(cfg)], cwd=root,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        servers.append(p)
        base = f"http://127.0.0.1:{port}"
        for _ in range(100):
            try:
                if httpx.get(base + "/health", timeout=0.5).status_code == 200:
                    return base
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
        raise RuntimeError("fake server did not start")

    yield start
    for p in servers:
        p.terminate()
        p.wait(timeout=10)


SILENT_SERVER = """
import asyncio, sys
async def handle(reader, writer):
    await reader.read(65536)
    await asyncio.sleep(3600)  # accept, read, never answer
async def main():
    srv = await asyncio.start_server(handle, "127.0.0.1", int(sys.argv[1]), backlog=1024)
    print("ready", flush=True)
    await asyncio.sleep(3600)
asyncio.run(main())
"""

STATS_POLLER = """
import sys, time, httpx
seen = []
for _ in range(int(sys.argv[2])):
    try:
        seen.append(httpx.get(sys.argv[1] + "/stats", timeout=1).json()["queue_len"])
    except Exception:
        pass
    time.sleep(0.1)
print(max(seen, default=-1), flush=True)
"""


def with_one_rerun_on_send_lag(attempt):
    """Run ``attempt()`` -> records; re-run once if P99 send lag >= 10 ms (SPEC 7.1: an invalid run is re-run).

    The dev Mac has machine-wide pauses under memory pressure (docs/notes/P2-baseline-harness.md §11) that can hit
    any process. Real runs record their own send lag and are re-run when invalid; this test does the same, once. All
    other assertions apply to the attempt that is returned. The test helpers (silent server, /stats poller) run in
    their own processes, so they never compete with the load generator for the interpreter lock.
    """
    for k in range(2):
        out = attempt()
        p99 = metrics.percentile(lags_ms(out[0]), 99)
        if p99 < 10.0:
            return out
        print(f"attempt {k + 1}: P99 send lag {p99:.2f} ms >= 10 ms" + ("; re-running once" if k == 0 else ""))
    raise AssertionError(f"P99 send lag {p99:.2f} ms in two attempts")


def test_sends_stay_on_schedule_when_server_never_answers():
    """A server that accepts connections but never responds. A closed-loop client would stall after the first
    request; an open-loop one sends all 150 on schedule (and they all time out)."""
    port = free_port()
    srv = subprocess.Popen([sys.executable, "-c", SILENT_SERVER, str(port)], stdout=subprocess.PIPE, text=True)
    try:
        assert srv.stdout.readline().strip() == "ready"
        rows = trace(rate=200, n=150)  # 150 requests in ~0.75 s

        def attempt():
            return (client.run(f"http://127.0.0.1:{port}/v1/chat/completions", rows, bodies(rows), timeout_s=1.5),)

        (recs,) = with_one_rerun_on_send_lag(attempt)
    finally:
        srv.kill()
        srv.wait()
    assert all(r["t_send_ns"] is not None for r in recs)  # every request was sent
    assert all(r["status"] == "timeout" for r in recs)
    # the last request was sent at its scheduled time, long before the first one could have finished
    assert recs[-1]["t_send_ns"] < recs[0]["t_send_ns"] + int(1.5e9)


def test_open_loop_above_capacity_sends_on_schedule_while_queue_grows(fake_server):
    """Fake sequential server: S = 10 + (3 - 1) * 5 = 20 ms, so capacity mu = 50 req/s. Offer 150 req/s for 200
    requests (~1.3 s). Expected: sends stay on schedule (P99 lag < 10 ms) while the queue grows, so TTFT grows
    roughly linearly with i: request i waits ~ i*S - t_i. The last one waits ~ 200*0.02 - 1.33 = 2.7 s."""
    base = fake_server(prefill_ms=10, per_token_ms=5, output_tokens=3)
    rows = trace(rate=150, n=200)

    def attempt():
        poller = subprocess.Popen([sys.executable, "-c", STATS_POLLER, base, "30"], stdout=subprocess.PIPE, text=True)
        recs = client.run(base + "/v1/chat/completions", rows, bodies(rows), timeout_s=30)
        max_queue = int(poller.communicate(timeout=30)[0].strip())
        return recs, max_queue

    recs, max_queue = with_one_rerun_on_send_lag(attempt)
    recs, early = client.finalize(recs, lambda s: len(s.split()))
    assert not early
    assert all(r["status"] == "ok" and r["n_out"] == 3 for r in recs)
    for r in recs:
        schema.validate_request(r)
    ttft = np.array([metrics.ttft_s(r) for r in recs])
    assert ttft[:10].mean() < 0.15  # queue starts empty
    assert ttft[-10:].mean() > 1.5  # ...and keeps growing: ~2.7 s expected
    assert np.corrcoef(np.arange(len(ttft)), ttft)[0, 1] > 0.95  # growth ~ linear in i
    assert max_queue > 50  # the server-side queue really built up


def test_role_only_and_empty_chunks_are_not_content(fake_server):
    base = fake_server(prefill_ms=30, per_token_ms=5, output_tokens=2)
    rows = trace(rate=5, n=2)
    recs = client.run(base + "/v1/chat/completions", rows, bodies(rows), timeout_s=10)
    for r in recs:
        # the role-only chunk arrives right away; t_first must be the first " ok" (>= prefill 30 ms later)
        assert r["t_first_ns"] - r["t_send_ns"] >= 25_000_000
        assert len(r["chunk_times_ns"]) == 2 and r["output_text"] == " ok ok"


def test_client_records_finish_reason_from_final_chunk(fake_server):
    """v1.2 (P3-AC7a): "stop" when the model ends by itself, "length" when max_tokens cuts it."""
    base = fake_server(prefill_ms=5, per_token_ms=1, output_tokens=4)
    rows = trace(rate=20, n=2)
    short = {**BODY, "max_tokens": 3}
    recs = client.run(base + "/v1/chat/completions", rows, {rows[0]["sample_id"]: BODY,
                                                            rows[1]["sample_id"]: short}, timeout_s=10)
    assert [r["status"] for r in recs] == ["ok", "ok"]
    assert recs[0]["finish_reason"] == "stop" and len(recs[0]["chunk_times_ns"]) == 4
    assert recs[1]["finish_reason"] == "length" and len(recs[1]["chunk_times_ns"]) == 3
    out, _ = client.finalize(recs, lambda s: len(s.split()))
    for r in out:
        schema.validate_request(r)


def test_failed_request_has_null_finish_reason():
    rows = trace(rate=50, n=1)
    recs = client.run(f"http://127.0.0.1:{free_port()}/v1/chat/completions", rows, bodies(rows), timeout_s=2)
    assert recs[0]["finish_reason"] is None


def test_empty_completion_is_an_error():
    recs = [{**client.new_record(0, "s", 0, False), "status": "ok", "error": None, "t_send_ns": 1,
             "t_last_ns": 2, "output_text": ""}]
    out, _ = client.finalize(recs, lambda s: len(s.split()))
    assert out[0]["status"] == "error" and out[0]["error"] == "empty completion"
    schema.validate_request(out[0])


def test_connection_refused_is_recorded_as_error():
    rows = trace(rate=50, n=3)
    recs = client.run(f"http://127.0.0.1:{free_port()}/v1/chat/completions", rows, bodies(rows), timeout_s=2)
    assert all(r["status"] == "error" and "Connect" in r["error"] for r in recs)


def test_early_stop_on_saturation(fake_server):
    """S = 100 ms (mu = 10/s), offered 100/s for 120 requests. Requests wait seconds; with a 0.5 s bound the run
    aborts once early_stop_count(100) = 6 measured requests have waited > 0.5 s without a first token."""
    base = fake_server(prefill_ms=100, per_token_ms=0, output_tokens=1)
    rows = trace(rate=100, n=120)
    t = time.perf_counter()
    recs = client.run(base + "/v1/chat/completions", rows, bodies(rows), timeout_s=60, early_stop_ttft_s=0.5)
    elapsed = time.perf_counter() - t
    recs, early = client.finalize(recs, lambda s: len(s.split()))
    assert early
    assert elapsed < 6  # the full run would take ~12 s
    assert any(r["error"] == client.ABORTED for r in recs)
    for r in recs:
        schema.validate_request(r)
    s = metrics.summarize(recs, n_total=120, slo=metrics.TEXT_SLO, run_id="r", exp_id="e")
    assert s["slo"]["meets"] is False


def test_early_stop_count_is_a_provable_p95_bound():
    """k = n - floor(0.95 (n - 1)) values above a bound force numpy's linear P95 above it; k - 1 do not always."""
    assert client.early_stop_count(50) == 4 and client.early_stop_count(180) == 10
    bound = 5.0
    for n in (20, 50, 70, 100, 180, 245):
        k = client.early_stop_count(n)
        forced = [0.0] * (n - k) + [bound + 1e-9] * k  # worst case: the other values are tiny
        assert metrics.percentile(forced, 95) > bound
        weaker = [0.0] * (n - k + 1) + [bound + 1e-9] * (k - 1)
        assert metrics.percentile(weaker, 95) <= bound  # one fewer is not enough in the worst case


def test_open_loop_has_no_hidden_connection_cap():
    """P5: the aiohttp session must not cap in-flight requests (its default is 100): request 101 would wait for a free
    connection, a hidden closed loop. 150 streams are held open ~1.5 s while 150 requests are sent within ~1.5 s: every
    send must happen on schedule, and the server must have seen > 100 streams open at once."""
    import asyncio
    import threading

    from aiohttp import web

    state = {"open": 0, "max": 0}
    ready = threading.Event()
    box: dict = {}

    async def handler(request):
        await request.read()
        state["open"] += 1
        state["max"] = max(state["max"], state["open"])
        resp = web.StreamResponse(headers={"content-type": "text/event-stream"})
        await resp.prepare(request)
        try:
            await resp.write(b'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}\n\n')
            await asyncio.sleep(1.5)
            await resp.write(b'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}\n\n')
            await resp.write(b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n')
            await resp.write(b"data: [DONE]\n\n")
        finally:
            state["open"] -= 1
        return resp

    def serve():
        async def main():
            app = web.Application()
            app.router.add_post("/v1/chat/completions", handler)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            box["port"] = site._server.sockets[0].getsockname()[1]
            box["stop"] = asyncio.Event()
            box["loop"] = asyncio.get_running_loop()
            ready.set()
            await box["stop"].wait()
            await runner.cleanup()

        asyncio.run(main())

    th = threading.Thread(target=serve, daemon=True)
    th.start()
    assert ready.wait(10)
    try:
        rows = [{"i": k, "t_offset_s": k * 0.01, "sample_id": f"s{k}"} for k in range(150)]
        bodies = {r["sample_id"]: {"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 4,
                                   "temperature": 0, "stream": True} for r in rows}
        recs = client.run(f"http://127.0.0.1:{box['port']}/v1/chat/completions", rows, bodies, n_total=150,
                          timeout_s=30)
    finally:
        box["loop"].call_soon_threadsafe(box["stop"].set)
        th.join(10)
    assert all(r["status"] == "ok" and r["finish_reason"] == "stop" for r in recs)
    lag_ms = [(r["t_send_ns"] - r["t_sched_ns"]) / 1e6 for r in recs]
    assert state["max"] > 100  # more streams were open at once than any default pool allows
    assert max(lag_ms) < 100, "a request waited for a free connection: the loop is not open"


def test_sharded_run_is_open_loop_and_returns_the_same_records(fake_server):
    """P5 `loadgen.workers`: 3 worker processes replay one trace on a common clock. Same records as the single-process
    client (every request once, in trace order, valid), sends on schedule (P99 lag < 10 ms), one early-stop decision."""
    base = fake_server(prefill_ms=10, per_token_ms=2, output_tokens=4)
    rows = trace(rate=40, n=90)
    diag: dict = {}
    recs = client.run(base + "/v1/chat/completions", rows, bodies(rows), n_total=90, timeout_s=30, workers=3, diag=diag)
    recs, early = client.finalize(recs, lambda s: len(s.split()))
    assert not early and [r["i"] for r in recs] == list(range(90))
    assert all(r["status"] == "ok" and r["n_out"] == 4 and r["finish_reason"] == "stop" for r in recs)
    for r in recs:
        schema.validate_request(r)
    # one t0 for all workers: scheduled times equal t0 + offset in every shard, so they form one consistent schedule
    t0s = {r["t_sched_ns"] - int(row["t_offset_s"] * 1e9) for r, row in zip(recs, rows, strict=True)}
    assert len(t0s) == 1
    assert diag["workers"] == 3 and len(diag["per_worker_max_stall_ms"]) == 3
    # the clock is shared, so the lag of a request is comparable across shards; generous bound for a busy test machine
    assert np.percentile(lags_ms(recs), 99) < 50


def test_sharded_early_stop_applies_to_the_whole_trace(fake_server):
    """Early stop counts slow requests over ALL shards (shared flags): the same saturated setup as the single-process
    test aborts, even though each of the 3 shards alone holds fewer slow requests than early_stop_count needs."""
    base = fake_server(prefill_ms=100, per_token_ms=0, output_tokens=1)
    rows = trace(rate=100, n=120)
    t = time.perf_counter()
    recs = client.run(base + "/v1/chat/completions", rows, bodies(rows), n_total=120, timeout_s=60,
                      early_stop_ttft_s=0.5, workers=3)
    elapsed = time.perf_counter() - t
    recs, early = client.finalize(recs, lambda s: len(s.split()))
    assert early and elapsed < 8  # the full run would take ~12 s
    assert any(r["error"] == client.ABORTED for r in recs) and len(recs) == 120


def test_loadgen_workers_config_rules():
    from pydantic import ValidationError

    from llmserve import config as cfg

    assert cfg.LoadgenConfig().workers == 1  # P2-P4 behaviour is the default
    assert cfg.LoadgenConfig(workers=2).workers == 2
    with pytest.raises(ValidationError):
        cfg.LoadgenConfig(mode="back_to_back", warmup_split="dev", warmup_n=20, warmup_seed=1, workers=2)
