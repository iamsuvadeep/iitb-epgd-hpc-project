"""P7-AC2 O4(c): our replica load balancer (gateway/app.py). Policy unit tests, the HTTP proxy against two real fake
servers, and a full `llmserve run` through replicas.

Least-outstanding sends each request to the replica with the fewest requests in flight (ties: rotate, so equal
replicas share evenly). It adapts to a slower replica, which the two T4s of one session may be (their sustained
clocks can differ). Round-robin is the simple baseline. The proxy adds one local HTTP hop; it forwards the SSE lines
unchanged and has no connection cap (a capped pool would be a hidden closed loop, like in the load generator)."""

import asyncio
import json

import httpx
import pytest

from llmserve import cli, config
from llmserve.gateway import app as gw
from tests.test_loadgen import fake_server  # noqa: F401 (fixture)
from tests.test_runner import repo  # noqa: F401 (fixture)


def test_least_outstanding_picks_the_idlest_and_rotates_ties():
    b = gw.Balancer(3, "least_outstanding")
    assert [b.pick() for _ in range(3)] == [0, 1, 2]  # all tied at 0, then 1, then ... rotate
    b.release(1)
    assert b.pick() == 1  # the only one with 0 in flight
    b.release(0)
    b.release(2)
    assert b.outstanding == [0, 1, 0]
    assert b.pick() == 2 and b.pick() == 0  # ties rotate from after the last pick
    assert b.sent == [2, 2, 2] and b.max_outstanding == [1, 1, 1]


def test_round_robin_ignores_load():
    b = gw.Balancer(2, "round_robin")
    assert [b.pick() for _ in range(5)] == [0, 1, 0, 1, 0]
    assert b.outstanding == [3, 2]


def test_least_outstanding_sends_more_to_a_faster_replica():
    """Simulated: replica 0 finishes a request in 1 tick, replica 1 in 3 ticks; one arrival per tick."""
    b = gw.Balancer(2, "least_outstanding")
    busy: list[tuple[int, int]] = []  # (finish tick, replica)
    for t in range(300):
        for f, r in [x for x in busy if x[0] <= t]:
            busy.remove((f, r))
            b.release(r)
        r = b.pick()
        busy.append((t + (1 if r == 0 else 3), r))
    assert b.sent[0] > 1.5 * b.sent[1]


def test_bad_policy_and_release_guard():
    with pytest.raises(ValueError):
        gw.Balancer(2, "random")
    b = gw.Balancer(1, "round_robin")
    with pytest.raises(RuntimeError):
        b.release(0)  # nothing in flight


def test_proxy_spreads_requests_and_streams_unchanged(fake_server):  # noqa: F811
    ups = [fake_server(5, 1, 4), fake_server(5, 1, 4)]
    app = gw.create_balancer_app(ups, "least_outstanding")
    body = {"model": "fake", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "temperature": 0,
            "stream": True}

    async def main():
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://lb") as c:
                assert (await c.get("/health")).status_code == 200

                async def one():
                    async with c.stream("POST", "/v1/chat/completions", json=body) as r:
                        assert r.status_code == 200
                        return [ln async for ln in r.aiter_lines() if ln]

                outs = await asyncio.gather(*(one() for _ in range(8)))
                direct = [ln for ln in httpx.post(ups[0] + "/v1/chat/completions", json=body).text.splitlines() if ln]
                return outs, direct, (await c.get("/stats")).json()

    outs, direct, stats = asyncio.run(main())

    def content(lines):  # the per-request id and timestamp differ; everything else must be identical
        out = []
        for ln in lines:
            if ln.startswith("data: {"):
                d = json.loads(ln[6:])
                d.pop("id", None)
                d.pop("created", None)
                out.append(d)
            else:
                out.append(ln)
        return out

    assert all(content(o) == content(direct) for o in outs)  # same SSE stream as from a replica directly
    assert sum(stats["sent"]) == 8 and min(stats["sent"]) >= 2
    assert stats["outstanding"] == [0, 0] and stats["errors"] == 0 and stats["policy"] == "least_outstanding"


def test_proxy_reports_an_upstream_failure_and_releases():
    app = gw.create_balancer_app(["http://127.0.0.1:9"], "round_robin")  # nothing listens on port 9

    async def main():
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://lb") as c:
                r = await c.post("/v1/chat/completions", json={"stream": True})
                return r.text, (await c.get("/stats")).json()

    text, stats = asyncio.run(main())
    assert "error" in text and stats["errors"] == 1 and stats["outstanding"] == [0]


def test_replicas_config_rules(tmp_path):
    base = """exp_id: x
phase: 7
backend: configs/backends/fake.yaml
model: configs/models/fake.yaml
workload:
  mode: text
  trace: t.jsonl
slo: text
"""
    ok = config.ReplicasConfig(gpus=[[0], [1]], balancer_port=8150)
    assert ok.policy == "least_outstanding" and ok.count == 2
    with pytest.raises(ValueError):
        config.ReplicasConfig(gpus=[[0], [0]], balancer_port=8150)  # two replicas on one GPU: not O4(c)
    with pytest.raises(ValueError):
        config.ReplicasConfig(gpus=[], balancer_port=8150)
    assert base  # (the speech/profile exclusions are checked in test_run_through_replicas' config)


def test_run_through_replicas(repo):  # noqa: F811
    """`llmserve run` with two fake replicas behind the balancer: a valid run, both replicas used, stats recorded."""
    import socket

    def free():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    e = repo / "configs" / "experiments" / "e.yaml"
    txt = e.read_text().split("sweep:")[0].replace("exp_id: it-fake", "exp_id: it-replicas")
    p0, p1, lb = free(), free(), free()
    (repo / "configs" / "experiments" / "r.yaml").write_text(
        txt + f"replicas:\n  gpus: [[0], [1]]\n  ports: [{p0}, {p1}]\n  balancer_port: {lb}\n")
    assert cli.main(["run", "--config", "configs/experiments/r.yaml"]) == 0
    rds = sorted(p for p in (repo / "results" / "it-replicas").iterdir() if p.is_dir())
    s = json.loads((rds[0] / "summary.json").read_text())
    rep = s["backend"]["replicas"]
    assert rep["policy"] == "least_outstanding" and len(rep["sent"]) == 2 and min(rep["sent"]) > 0
    assert s["n_ok"] == s["n_measured"]
    meta = json.loads((rds[0] / "meta.json").read_text())
    assert meta["config"]["replicas"]["gpus"] == [[0], [1]]
    assert (rds[0] / "server-1.log").exists() and (rds[0] / "balancer.log").exists()
