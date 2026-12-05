"""Speech gateway (P6-AC1; ARCH 1, 3.3 ``POST /v1/speech-translate``) and the replica load balancer (P7 O4c).

Speech gateway: ASR → prompt → LLM, streamed back.

Request: multipart ``file`` (16 kHz mono WAV) + form field ``sample_id``. Response: SSE.
1. The gateway posts the audio to the ASR server (``/v1/audio/transcriptions``) and waits for the transcript.
2. **First event:** ``data: {"asr_text", "t_asr_ms", "asr": {...}}``: the transcript, the ASR round trip as the
   gateway measured it (``t_asr_ms``), and the ASR server's own timing (queue, compute, encoder, batch size).
3. The transcript goes through the one prompt builder (``prompts.request_body``, SPEC 4.3) to the LLM backend's
   ``/v1/chat/completions`` with ``stream: true``; every SSE line of the LLM stream is forwarded unchanged, so the
   client reads LLM chunks exactly as in text mode (same TTFT/TPOT definitions, SPEC 5.1).

The gateway holds one aiohttp session with no connection cap (like the load generator, a capped pool would be a
hidden closed loop). It does no GPU work.
"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager

import aiohttp
from fastapi import (  # module level: FastAPI resolves the (string) annotations of the routes
    File,
    Form,
    Request,
    UploadFile,
)

from llmserve import config, prompts


def create_app(exp: config.Experiment, *, llm_base: str | None = None, asr_base: str | None = None):
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse

    b, a = exp.backend, exp.asr
    llm_url = (llm_base or f"http://{b.host}:{b.port}") + "/v1/chat/completions"
    asr_url = (asr_base or f"http://{a.host}:{a.port}") + "/v1/audio/transcriptions"
    state: dict = {"requests": 0, "errors": 0, "in_flight": 0, "max_in_flight": 0}

    @asynccontextmanager
    async def lifespan(app):
        conn = aiohttp.TCPConnector(limit=0)
        state["session"] = aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=None))
        yield
        await state["session"].close()

    app = FastAPI(title="llmserve speech gateway", lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok", "llm": llm_url, "asr": asr_url}

    @app.get("/stats")
    async def stats():
        return {k: v for k, v in state.items() if k != "session"}

    @app.post("/v1/speech-translate")
    async def speech_translate(file: UploadFile = File(...), sample_id: str = Form(...)):  # noqa: B008
        audio = await file.read()
        state["requests"] += 1
        state["in_flight"] += 1
        state["max_in_flight"] = max(state["max_in_flight"], state["in_flight"])
        session: aiohttp.ClientSession = state["session"]

        async def sse():
            try:
                t0 = time.perf_counter_ns()
                form = aiohttp.FormData()
                form.add_field("file", audio, filename=f"{sample_id}.wav", content_type="audio/wav")
                async with session.post(asr_url, data=form) as r:
                    if r.status != 200:
                        raise RuntimeError(f"ASR HTTP {r.status}: {(await r.text())[:300]}")
                    asr = await r.json()
                t_asr_ms = (time.perf_counter_ns() - t0) / 1e6
                first = {"asr_text": asr["text"], "t_asr_ms": round(t_asr_ms, 3), "asr": asr.get("timing"),
                         "audio_seconds": asr.get("audio_seconds")}
                yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n"
                body = prompts.request_body(asr["text"], exp.prompt, exp.model.id)
                async with session.post(llm_url, json=body, headers={"accept": "text/event-stream"}) as r:
                    if r.status != 200:
                        raise RuntimeError(f"LLM HTTP {r.status}: {(await r.text())[:300]}")
                    async for line in r.content:  # forward the LLM's SSE lines unchanged
                        yield line.decode("utf-8")
            except Exception as e:
                state["errors"] += 1
                yield f"data: {json.dumps({'error': {'message': f'{type(e).__name__}: {e}'[:500]}})}\n\n"
            finally:
                state["in_flight"] -= 1

        return StreamingResponse(sse(), media_type="text/event-stream")

    return app


# --- P7 O4(c): replica load balancer (ARCH 1: "load balancer for replicas") ------------------------------------------

POLICIES = ("least_outstanding", "round_robin")


class Balancer:
    """Which replica gets the next request. ``least_outstanding``: fewest requests in flight; ties go to the first
    replica after the previous pick, so equal replicas share evenly. ``round_robin``: in turn, whatever the load.
    Single-threaded (the asyncio event loop), so no locking."""

    def __init__(self, n: int, policy: str) -> None:
        if policy not in POLICIES or n < 1:
            raise ValueError(f"policy must be one of {POLICIES} and n >= 1, got {policy!r}, {n}")
        self.n, self.policy = n, policy
        self.outstanding = [0] * n
        self.max_outstanding = [0] * n
        self.sent = [0] * n
        self._last = -1

    def pick(self) -> int:
        order = [(self._last + 1 + k) % self.n for k in range(self.n)]
        i = order[0] if self.policy == "round_robin" else min(order, key=lambda j: self.outstanding[j])
        self._last = i
        self.outstanding[i] += 1
        self.sent[i] += 1
        self.max_outstanding[i] = max(self.max_outstanding[i], self.outstanding[i])
        return i

    def release(self, i: int) -> None:
        if self.outstanding[i] <= 0:
            raise RuntimeError(f"replica {i}: release without a request in flight")
        self.outstanding[i] -= 1

    def stats(self) -> dict:
        return {"policy": self.policy, "sent": list(self.sent), "outstanding": list(self.outstanding),
                "max_outstanding": list(self.max_outstanding)}


def create_balancer_app(upstreams: list[str], policy: str = "least_outstanding"):
    """``POST /v1/chat/completions`` forwarded to one of ``upstreams`` (base URLs) and its SSE lines streamed back
    unchanged; the replica is released when its stream ends (or fails, or the client goes away). ``/health`` is 200
    when every replica is healthy; ``/stats`` reports the balancer's counters."""
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, StreamingResponse

    bal = Balancer(len(upstreams), policy)
    state: dict = {"errors": 0, "requests": 0}

    @asynccontextmanager
    async def lifespan(app):
        conn = aiohttp.TCPConnector(limit=0)  # no cap: a capped pool would be a hidden closed loop
        state["session"] = aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=None))
        yield
        await state["session"].close()

    app = FastAPI(title="llmserve replica balancer", lifespan=lifespan)

    @app.get("/health")
    async def health():
        bad = []
        for u in upstreams:
            try:
                async with state["session"].get(u + "/health", timeout=aiohttp.ClientTimeout(total=5)) as r:
                    if r.status != 200:
                        bad.append(u)
            except Exception:
                bad.append(u)
        return JSONResponse({"status": "ok" if not bad else "degraded", "unhealthy": bad, "upstreams": upstreams},
                            status_code=200 if not bad else 503)

    @app.get("/stats")
    async def stats():
        return {**bal.stats(), "upstreams": upstreams, "requests": state["requests"], "errors": state["errors"]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.body()
        i = bal.pick()
        state["requests"] += 1

        async def sse():
            try:
                async with state["session"].post(upstreams[i] + "/v1/chat/completions", data=body,
                                                 headers={"content-type": "application/json",
                                                          "accept": "text/event-stream"}) as r:
                    if r.status != 200:
                        raise RuntimeError(f"replica {i} HTTP {r.status}: {(await r.text())[:300]}")
                    async for line in r.content:  # forward the replica's SSE lines unchanged
                        yield line
            except Exception as e:
                state["errors"] += 1
                yield (f"data: {json.dumps({'error': {'message': f'{type(e).__name__}: {e}'[:500]}})}\n\n").encode()
            finally:
                bal.release(i)

        return StreamingResponse(sse(), media_type="text/event-stream")

    return app
