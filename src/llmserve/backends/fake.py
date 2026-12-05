"""Deterministic fake model (P2-AC1): a sequential server with a known service time, for harness tests.

Timing model, copied from a real decoder: the prefill pass produces the first token, then each decode step produces
one more. For a request that gets k = min(output_tokens, max_tokens) tokens:

    token 1 at   prefill_ms
    token j at   prefill_ms + (j - 1) * per_token_ms
    service time S = prefill_ms + (k - 1) * per_token_ms

Deadlines are absolute (measured from the start of the job), so timer jitter does not accumulate over the tokens.
The output is ``k`` chunks of ``" ok"``: one token under the whitespace counter and under the Qwen2.5 / Llama-3
tokenizers, so the client's re-tokenised ``n_out`` equals k.
"""

from __future__ import annotations

import asyncio
import hashlib
import time

from llmserve.backends.api import _END, Engine, FifoEngine, Job
from llmserve.config import FakeBackendConfig

FAKE_TOKEN = " ok"
SERVED_MODEL = "fake"


def output_len(cfg: FakeBackendConfig, messages: list[dict]) -> int:
    """Tokens this request would produce before EOS (before the max_tokens cut)."""
    if cfg.length_mode == "fixed":
        return cfg.output_tokens
    user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    h = int.from_bytes(hashlib.sha256(user.encode()).digest()[:8], "big")
    return cfg.output_tokens_min + h % (cfg.output_tokens - cfg.output_tokens_min + 1)


def service_time_s(cfg: FakeBackendConfig, max_tokens: int = 256) -> float:
    k = min(cfg.output_tokens, max_tokens)
    return (cfg.prefill_ms + (k - 1) * cfg.per_token_ms) / 1000.0


class FakeEngine(FifoEngine):
    served_model = SERVED_MODEL

    def __init__(self, cfg: FakeBackendConfig) -> None:
        super().__init__()
        self.cfg = cfg

    async def run(self, job: Job) -> None:
        natural = output_len(self.cfg, job.messages)
        k = min(natural, job.max_tokens)
        t0 = time.perf_counter()
        for j in range(k):
            deadline = t0 + (self.cfg.prefill_ms + j * self.cfg.per_token_ms) / 1000.0
            delay = deadline - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            if job.cancelled:
                job.finish_reason = "abort"
                return
            job.emit(FAKE_TOKEN)
            job.n_tokens += 1
            if self.profile:
                self.make_profiler().tick()
        job.finish_reason = "length" if job.max_tokens < natural else "stop"


class SteppedFakeEngine(Engine):
    """vLLM-like fake continuous batcher (``engine: stepped``, P6-AC0(b)): many streams at once, and one engine step
    releases a token to every running stream in the same instant: the burst a real continuous batcher sends, which is
    what stressed the httpx client in P5 session 1.

    - Admission: the first token is emitted ``prefill_ms`` after the request arrives, on its own timer, so TTFT does
      not depend on the step phase (the A/B compares clients, so the server's latency should be as deterministic as
      possible).
    - Steps: a global clock; the next step is ``per_token_ms + step_ms_per_seq x n_active`` after the previous one
      (absolute deadlines). Each step emits one token to every active stream; a stream leaves after k tokens.
    Harness only: never a model result.
    """

    served_model = SERVED_MODEL

    def __init__(self, cfg: FakeBackendConfig) -> None:
        self.cfg = cfg
        self.active: list[tuple[Job, int]] = []  # (job, tokens to produce in total)
        self._wake: asyncio.Event | None = None
        self._ticker: asyncio.Task | None = None
        self._admits: set[asyncio.Task] = set()
        self.in_system = 0
        self.max_in_system = 0
        self.requests_done = 0
        self.requests_cancelled = 0
        self.tokens_generated = 0
        self.steps_run = 0

    async def start(self) -> None:
        self._wake = asyncio.Event()
        self._ticker = asyncio.create_task(self._loop())
        self.ready = True

    async def stop(self) -> None:
        self.ready = False
        for t in [self._ticker, *self._admits]:
            if t:
                t.cancel()

    def submit(self, job: Job) -> None:
        self.in_system += 1
        self.max_in_system = max(self.max_in_system, self.in_system)
        t = asyncio.get_running_loop().create_task(self._admit(job))
        self._admits.add(t)
        t.add_done_callback(self._admits.discard)

    def _finish(self, job: Job, reason: str) -> None:
        job.finish_reason = reason
        self.in_system -= 1
        self.requests_done += 1
        self.tokens_generated += job.n_tokens
        job.out.put_nowait(_END)

    async def _admit(self, job: Job) -> None:
        natural = output_len(self.cfg, job.messages)
        k = min(natural, job.max_tokens)
        reason = "length" if job.max_tokens < natural else "stop"
        await asyncio.sleep(self.cfg.prefill_ms / 1000.0)
        if job.cancelled:
            self.requests_cancelled += 1
            self._finish(job, "abort")
            return
        job.emit(FAKE_TOKEN)
        job.n_tokens = 1
        if k == 1:
            self._finish(job, reason)
            return
        job.finish_reason = reason  # final value, set when the stream ends
        self.active.append((job, k))
        assert self._wake is not None
        self._wake.set()

    async def _loop(self) -> None:
        assert self._wake is not None
        last = time.perf_counter()
        while True:
            if not self.active:
                self._wake.clear()
                await self._wake.wait()
                last = time.perf_counter()
            period = (self.cfg.per_token_ms + self.cfg.step_ms_per_seq * len(self.active)) / 1000.0
            deadline = last + period
            delay = deadline - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            last = deadline
            self.steps_run += 1
            still = []
            for job, k in self.active:
                if job.cancelled:
                    self.requests_cancelled += 1
                    self._finish(job, "abort")
                    continue
                job.emit(FAKE_TOKEN)
                job.n_tokens += 1
                if job.n_tokens >= k:
                    self._finish(job, job.finish_reason or "stop")
                else:
                    still.append((job, k))
            self.active = still

    def stats(self) -> dict:
        return {"queue_len": 0, "active_batch_size": len(self.active), "max_in_system": self.max_in_system,
                "batches_run": self.steps_run, "requests_done": self.requests_done,
                "requests_cancelled": self.requests_cancelled, "tokens_generated": self.tokens_generated,
                "padding_tokens": 0, "gpu_memory": None}
