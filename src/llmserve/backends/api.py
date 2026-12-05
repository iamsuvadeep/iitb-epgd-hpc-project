"""Shared FastAPI app for every backend of ours (ARCH §3.3).

Routes:
- ``POST /v1/chat/completions``: OpenAI-compatible subset. With ``stream: true`` the response is SSE: ``data:`` lines
  holding ``chat.completion.chunk`` objects, ending with ``data: [DONE]``. We copy vLLM's chunk sequence so the same
  client measures both: first a chunk with ``delta = {"role": "assistant", "content": ""}`` (no content), then one
  chunk per text delta, then an empty delta with ``finish_reason`` ("stop" at EOS, "length" at ``max_tokens``).
- ``GET /health``: 200 once the engine is loaded and warm, 503 before.
- ``GET /stats``: queue length, active batch size, batches run, padding tokens, device memory.

An *engine* does the work. This module also provides ``FifoEngine``: a base class for engines that serve **one request
at a time in arrival order** (the fake backend and the ``hf_sequential`` baseline). A single worker task takes jobs
from an ``asyncio.Queue``; the HTTP handler streams the job's deltas as they arrive. If the client goes away, the job
is marked cancelled: a queued job is skipped, a running one is asked to stop at its next token.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

_END = object()  # sentinel on a job's output queue


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """The subset of the OpenAI request our backends accept. Unknown OpenAI fields are ignored (as OpenAI-compatible
    servers do), but decoding is fixed by SPEC §4.3: greedy only."""

    model_config = ConfigDict(extra="ignore")
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = 0.0
    stream: bool = False


@dataclass
class Job:
    """One request inside an engine."""

    messages: list[dict[str, str]]
    max_tokens: int
    out: asyncio.Queue = field(default_factory=asyncio.Queue)
    cancelled: bool = False
    finish_reason: str | None = None
    n_tokens: int = 0  # tokens generated (engine-side count, for /stats)
    error: str | None = None
    t_enqueue: float = field(default_factory=time.perf_counter)
    t_enqueue_ns: int = 0  # set by batching engines (perf_counter_ns, the client's clock on the same machine)

    def emit(self, text: str) -> None:
        self.out.put_nowait(text)


class Engine:
    """Interface: an engine loads/warms in ``start`` and serves jobs via ``submit``."""

    served_model: str = "engine"
    ready: bool = False
    profile: dict | None = None  # {"dir", "start_s", "duration_s"}: a torch.profiler window (SPEC 8.1)
    profiler = None

    def make_profiler(self):
        """Create the profiling window (call from the thread that will tick it). Armed on the first tick."""
        if self.profile and self.profiler is None:
            from llmserve.profiling.window import TimedProfiler

            self.profiler = TimedProfiler(self.profile["dir"], self.profile["start_s"], self.profile["duration_s"],
                                          arm_on_first_tick=True, gzip_output=True,
                                          log=lambda s: print(s, flush=True))
        return self.profiler

    async def start(self) -> None:
        raise NotImplementedError

    async def stop(self) -> None:
        pass

    def submit(self, job: Job) -> None:
        raise NotImplementedError

    def stats(self) -> dict[str, Any]:
        raise NotImplementedError


class FifoEngine(Engine):
    """One request at a time, first come first served. Subclasses implement ``load`` and ``run``."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[Job] | None = None
        self._worker: asyncio.Task | None = None
        self.active = 0
        self.batches_run = 0  # one "batch" = one request for a sequential engine
        self.requests_done = 0
        self.requests_cancelled = 0
        self.tokens_generated = 0
        self.max_in_system = 0  # peak of (queued + running) seen at submit: 1 means requests never overlapped

    async def load(self) -> None:  # load weights and warm up
        pass

    async def run(self, job: Job) -> None:  # generate; call job.emit(text) per delta; set job.finish_reason
        raise NotImplementedError

    def device_memory(self) -> dict[str, Any] | None:
        return None

    async def start(self) -> None:
        self._queue = asyncio.Queue()
        await self.load()
        self._worker = asyncio.create_task(self._loop())
        self.ready = True

    async def stop(self) -> None:
        self.ready = False
        if self._worker:
            self._worker.cancel()
        await self.close_profiler()

    async def close_profiler(self) -> None:
        if self.profiler is not None:
            self.profiler.close()

    def submit(self, job: Job) -> None:
        assert self._queue is not None, "engine not started"
        self._queue.put_nowait(job)
        self.max_in_system = max(self.max_in_system, self._queue.qsize() + self.active)

    async def _loop(self) -> None:
        assert self._queue is not None
        while True:
            job = await self._queue.get()
            if job.cancelled:
                self.requests_cancelled += 1
                continue
            self.active = 1
            try:
                await self.run(job)
            except Exception as e:  # report to this client, keep serving the others
                job.error = f"{type(e).__name__}: {e}"
            finally:
                self.active = 0
                self.batches_run += 1
                self.requests_done += 1
                self.tokens_generated += job.n_tokens
                job.out.put_nowait(_END)

    def stats(self) -> dict[str, Any]:
        return {
            "queue_len": self._queue.qsize() if self._queue else 0,
            "active_batch_size": self.active,
            "max_in_system": self.max_in_system,
            "batches_run": self.batches_run,
            "requests_done": self.requests_done,
            "requests_cancelled": self.requests_cancelled,
            "tokens_generated": self.tokens_generated,
            "padding_tokens": 0,  # no batching, so no padding
            "gpu_memory": self.device_memory(),
        }


# --- SSE helpers ---------------------------------------------------------------------------------------------

def _chunk(cid: str, created: int, model: str, delta: dict, finish: str | None) -> str:
    obj = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
           "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}]}
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


async def _drain(job: Job) -> AsyncIterator[str]:
    while True:
        item = await job.out.get()
        if item is _END:
            return
        yield item


def create_app(engine: Engine) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await engine.start()
        yield
        await engine.stop()

    app = FastAPI(title=f"llmserve backend ({engine.served_model})", lifespan=lifespan)

    @app.get("/health")
    async def health():
        if not engine.ready:
            return JSONResponse({"status": "loading"}, status_code=503)
        return {"status": "ok", "model": engine.served_model}

    @app.get("/stats")
    async def stats():
        return engine.stats()

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest):
        if not engine.ready:
            raise HTTPException(503, "engine not ready")
        if req.model != engine.served_model:
            raise HTTPException(404, f"model {req.model!r} not served (this server: {engine.served_model!r})")
        if req.temperature != 0:
            raise HTTPException(400, "only greedy decoding (temperature 0) is supported (SPEC 4.3)")
        job = Job(messages=[m.model_dump() for m in req.messages], max_tokens=req.max_tokens)
        engine.submit(job)
        cid, created, model = f"chatcmpl-{uuid.uuid4().hex[:16]}", int(time.time()), engine.served_model

        if not req.stream:
            text = "".join([t async for t in _drain(job)])
            if job.error:
                raise HTTPException(500, job.error)
            return {"id": cid, "object": "chat.completion", "created": created, "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                 "finish_reason": job.finish_reason}],
                    "usage": {"completion_tokens": job.n_tokens}}

        async def sse() -> AsyncIterator[str]:
            try:
                yield _chunk(cid, created, model, {"role": "assistant", "content": ""}, None)
                async for text in _drain(job):
                    yield _chunk(cid, created, model, {"content": text}, None)
                if job.error:
                    yield f"data: {json.dumps({'error': {'message': job.error}})}\n\n"
                else:
                    yield _chunk(cid, created, model, {}, job.finish_reason or "stop")
                yield "data: [DONE]\n\n"
            finally:
                job.cancelled = True  # no-op if finished; stops a queued/running job if the client left

        return StreamingResponse(sse(), media_type="text/event-stream")

    return app
