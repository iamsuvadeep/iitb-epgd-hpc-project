"""O1: our own request-level batching on ``transformers`` (SPEC §6.2, P4-AC1).

**What it is.** Requests are grouped into a batch; the batch runs one prefill over all its prompts (left-padded to the
longest), then decode steps that each produce one token for every row, until every row has finished. Each row streams
its own tokens and ends its own response as soon as it finishes (EOS or ``max_tokens``). The batch is **request-level**:
once it runs, no new request can join; a request that arrives meanwhile waits for the whole batch (head-of-line
blocking, H3). That is the difference to continuous batching (vLLM, P5).

**Policies** (``StaticPolicy``, ``DynamicPolicy``; pure logic on an injected clock, unit-tested):
- **static(batch_size B, timeout_ms T)**: batches form on the *arrival* side. Arrivals fill an open batch; it closes
  when it holds B requests, or T after its first request arrived. Closed batches wait FIFO and run one at a time,
  whatever the GPU was doing when they closed. Aim: full, fixed-size batches; T bounds the wait at low load.
- **dynamic(max_batch M, max_wait_ms W)**: the batch forms on the *dispatch* side. When the GPU is free, take up to
  M of the oldest waiting requests; if fewer than M wait and the oldest has waited less than W, wait (until W or M).
  Batch size follows the queue: under load, everything that queued during the last batch runs together.
Both are FIFO (no request is overtaken) and starvation-free (bounded wait). Cancelled requests are dropped at
dispatch.

**Waste** (P4-AC4), per batch with prompt lengths L_i and generated lengths g_i (EOS included), B rows:
- prefill computes B · max(L) token positions; ``padding_tokens`` = B · max(L) − Σ L_i;
- decode runs D = max(g) − 1 forward passes over all B rows (the first token comes from the prefill); a finished row
  still occupies its slot: ``idle_slot_tokens`` = B · D − Σ (g_i − 1);
- waste fraction of computed tokens = (padding + idle slots) / (B · max(L) + B · D).

**Decode loop** (``HfBatchRunner``, written by us instead of ``generate`` so each row streams and finishes on its own
and every step is timed): left padding with an attention mask, position ids = cumsum(mask) − 1 (as ``generate``
computes them), ``logits_to_keep=1`` in the prefill (all-position logits would be B · L × 128 256 × 2 bytes, ~4 GB at
B = 64), greedy argmax, the library's ``DynamicCache``. Finished rows keep being fed (their slot is computed and
wasted, as in any request-level batcher). Decoding settings are the baseline's (``hf_sequential.load_hf``: pure greedy,
FP16, SDPA). At B = 1 the loop is the same computation as ``generate`` (smoke test on the dev model).

Server-side times are ``time.perf_counter_ns()``, the same monotonic clock as the client's on the same machine, so the
per-batch log lines in ``server.log`` (``batch {json}``) can be placed on the client's timeline (head-of-line figure).
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from llmserve import prompts
from llmserve.backends.api import _END, Engine, Job
from llmserve.backends.hf_sequential import WARMUP_SENTENCE, DeltaStreamer

# --- policies ----------------------------------------------------------------------------------------------------


class _Policy:
    max_batch: int
    dropped: int = 0

    def _live(self, jobs: list) -> list:
        out = [j for j in jobs if not j.cancelled]
        self.dropped += len(jobs) - len(out)
        return out


class StaticPolicy(_Policy):
    """static(B, timeout): arrival-side batches closed by size or by the timeout since their first arrival."""

    def __init__(self, batch_size: int, timeout_s: float) -> None:
        self.batch_size = self.max_batch = batch_size
        self.timeout_s = timeout_s
        self.open: list[tuple[Any, float]] = []
        self.closed: deque[list] = deque()
        self.dropped = 0

    def _close_due(self, now: float) -> None:
        if self.open and now >= self.open[0][1] + self.timeout_s:
            self.closed.append([j for j, _ in self.open])
            self.open = []

    def add(self, job, now: float) -> None:
        self._close_due(now)  # a batch whose timeout passed before this arrival is already closed
        self.open.append((job, now))
        if len(self.open) >= self.batch_size:
            self.closed.append([j for j, _ in self.open])
            self.open = []

    def next_batch(self, now: float) -> list | None:
        self._close_due(now)
        while self.closed:
            b = self._live(self.closed.popleft())
            if b:
                return b
        return None

    def next_deadline(self, now: float) -> float | None:
        if self.closed:
            return now
        return self.open[0][1] + self.timeout_s if self.open else None

    def waiting(self) -> int:
        return len(self.open) + sum(len(b) for b in self.closed)


class DynamicPolicy(_Policy):
    """dynamic(max_batch, max_wait): when the GPU is free, up to max_batch oldest requests; waits at most max_wait
    (from the oldest request's arrival) for a fuller batch."""

    def __init__(self, max_batch: int, max_wait_s: float) -> None:
        self.max_batch, self.max_wait_s = max_batch, max_wait_s
        self.q: deque[tuple[Any, float]] = deque()
        self.dropped = 0

    def add(self, job, now: float) -> None:
        self.q.append((job, now))

    def next_batch(self, now: float) -> list | None:
        while self.q and (len(self.q) >= self.max_batch or now >= self.q[0][1] + self.max_wait_s):
            n = min(self.max_batch, len(self.q))
            b = self._live([self.q.popleft()[0] for _ in range(n)])
            if b:
                return b
        return None

    def next_deadline(self, now: float) -> float | None:
        if not self.q:
            return None
        return now if len(self.q) >= self.max_batch else self.q[0][1] + self.max_wait_s

    def waiting(self) -> int:
        return len(self.q)


def make_policy(cfg) -> StaticPolicy | DynamicPolicy:
    if cfg.kind == "static":
        return StaticPolicy(cfg.batch_size, cfg.timeout_ms / 1000.0)
    return DynamicPolicy(cfg.max_batch, cfg.max_wait_ms / 1000.0)


def policy_desc(cfg) -> str:
    return (f"static(B={cfg.batch_size}, timeout={cfg.timeout_ms:g} ms)" if cfg.kind == "static"
            else f"dynamic(max_batch={cfg.max_batch}, max_wait={cfg.max_wait_ms:g} ms)")


# --- waste accounting (P4-AC4) ---------------------------------------------------------------------------------


def batch_waste(prompt_lens: list[int], gen_lens: list[int]) -> dict:
    """Padding and idle-slot tokens of one batch (definitions in the module docstring)."""
    b = len(prompt_lens)
    lmax = max(prompt_lens)
    d = max(max(gen_lens) - 1, 0)
    pad = b * lmax - sum(prompt_lens)
    useful_decode = sum(max(g - 1, 0) for g in gen_lens)
    idle = b * d - useful_decode
    computed = b * lmax + b * d
    return {"batch_size": b, "prompt_max": lmax, "decode_steps": d, "padding_tokens": pad,
            "idle_slot_tokens": idle, "computed_prefill_tokens": b * lmax, "computed_decode_tokens": b * d,
            "useful_decode_tokens": useful_decode,
            "waste_frac": (pad + idle) / computed if computed else 0.0,
            "padding_frac_prefill": pad / (b * lmax) if lmax else 0.0,
            "idle_frac_decode": idle / (b * d) if d else 0.0}


# --- batch runners (run on the worker thread) --------------------------------------------------------------------


class _RowDetok(DeltaStreamer):
    """Per-row incremental detokeniser (same rule as the baseline's streamer: emit after every token, hold back an
    incomplete UTF-8 character)."""

    def __init__(self, tokenizer, emit) -> None:
        super().__init__(tokenizer, emit)
        self.prompt_seen = True

    def push(self, token_id: int) -> None:
        self.ids.append(token_id)
        self._flush(final=False)


class FakeBatchRunner:
    """Deterministic fake model with batch timing (``config.FakeBatchTiming``); output " ok" chunks (1 token each)."""

    def __init__(self, timing) -> None:
        self.t = timing
        self.load_info = {"model": "fake", "timing": timing.model_dump()}

    def load(self) -> dict:
        return self.load_info

    def generate(self, messages_list, max_tokens, *, emit=None, cancelled=None, on_finish=None, tick=None,
                 sync_steps: bool = False) -> dict:
        from llmserve.backends.fake import FAKE_TOKEN, output_len

        b = len(messages_list)
        natural = [output_len(self.t, m) for m in messages_list]
        target = [min(n, mt) for n, mt in zip(natural, max_tokens, strict=True)]
        prompt_lens = [sum(len(m["content"].split()) for m in msgs) for msgs in messages_list]
        t0 = time.perf_counter()
        first = t0 + (self.t.prefill_ms + self.t.prefill_ms_per_seq * b) / 1000.0
        step = (self.t.step_ms + self.t.step_ms_per_seq * b) / 1000.0
        # The reported prefill and step times are the model's *scheduled* ones (deterministic, like the fake
        # sequential backend's service time); emission happens in real time at the absolute deadlines, so a late
        # wake-up of the sleeping thread never accumulates.
        gen, finish, step_s, k = [0] * b, [None] * b, [], 0
        while not all(finish):
            delay = first + k * step - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            if k > 0:
                step_s.append(step)
            for r in range(b):
                if finish[r]:
                    continue
                if cancelled and cancelled(r):
                    finish[r] = "abort"
                else:
                    gen[r] += 1
                    if emit:
                        emit(r, FAKE_TOKEN)
                    if gen[r] >= target[r]:
                        finish[r] = "length" if max_tokens[r] < natural[r] else "stop"
                if finish[r] and on_finish:
                    on_finish(r, finish[r], gen[r])
            if tick:
                tick()
            k += 1
        return {"prompt_lens": prompt_lens, "gen_lens": gen, "finish": finish, "prefill_s": first - t0,
                "step_s": step_s, "total_s": time.perf_counter() - t0}


class HfBatchRunner:
    """Our batched greedy decode loop on a transformers causal LM (module docstring)."""

    def __init__(self, cfg, mcfg) -> None:
        self.cfg, self.mcfg = cfg, mcfg
        self.tok = self.model = self.gen_cfg = None
        self.eos: set[int] = set()
        self.load_info: dict = {}

    def load(self) -> dict:
        from llmserve.backends.hf_sequential import load_hf

        self.tok, self.model, self.gen_cfg, self.load_info = load_hf(self.cfg, self.mcfg)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:  # Llama 3.2 ships no pad token; padded positions are masked anyway
            self.tok.pad_token = self.tok.eos_token
        eos = self.gen_cfg.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        return self.load_info

    def sync(self) -> None:
        import torch

        if self.cfg.device == "cuda":
            torch.cuda.synchronize()
        elif self.cfg.device == "mps":
            torch.mps.synchronize()

    def encode(self, messages_list) -> dict:
        texts = [prompts.render(self.tok, m, dict(self.mcfg.chat_template_kwargs)) for m in messages_list]
        return self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)

    def generate(self, messages_list, max_tokens, *, emit=None, cancelled=None, on_finish=None, tick=None,
                 sync_steps: bool = False, enc=None) -> dict:
        """Run one batch to completion. ``emit(row, text)`` streams deltas (None: no detokenisation, e.g. the
        offline benchmark); ``on_finish(row, reason, n_generated)`` fires when a row ends; ``tick()`` after every
        step (profiler). ``sync_steps``: synchronise the device before each step's clock read (the ``.tolist()``
        of the new tokens already waits for the step's kernels; the explicit sync makes that certain)."""
        import torch

        dev, b = self.cfg.device, len(messages_list)
        enc = enc if enc is not None else self.encode(messages_list)
        ids, mask = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
        prompt_lens = [int(x) for x in enc["attention_mask"].sum(1).tolist()]
        pos = mask.long().cumsum(-1) - 1
        pos.masked_fill_(mask == 0, 1)
        detok = [_RowDetok(self.tok, (lambda s, r=r: emit(r, s))) for r in range(b)] if emit else None
        gen: list[list[int]] = [[] for _ in range(b)]
        finish: list[str | None] = [None] * b

        def take(tokens: list[int]) -> None:
            for r in range(b):
                if finish[r]:
                    continue
                if cancelled and cancelled(r):
                    finish[r] = "abort"
                else:
                    t = tokens[r]
                    gen[r].append(t)
                    if detok:
                        detok[r].push(t)
                    if t in self.eos:
                        finish[r] = "stop"
                    elif len(gen[r]) >= max_tokens[r]:
                        finish[r] = "length"
                if finish[r]:
                    if detok:
                        detok[r].end()
                    if on_finish:
                        on_finish(r, finish[r], len(gen[r]))

        step_s: list[float] = []
        if sync_steps:
            self.sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True,
                             logits_to_keep=1)
            cache = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(-1)
            if sync_steps:
                self.sync()
            toks = nxt.tolist()
            prefill_s = time.perf_counter() - t0
            take(toks)
            if tick:
                tick()
            cur = pos[:, -1:]
            ones = mask.new_ones((b, 1))
            while not all(finish):
                t1 = time.perf_counter()
                mask = torch.cat([mask, ones], dim=1)
                cur = cur + 1
                out = self.model(input_ids=nxt[:, None], attention_mask=mask, position_ids=cur,
                                 past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                nxt = out.logits[:, -1, :].argmax(-1)
                if sync_steps:
                    self.sync()
                toks = nxt.tolist()
                step_s.append(time.perf_counter() - t1)
                take(toks)
                if tick:
                    tick()
        del cache, out
        return {"prompt_lens": prompt_lens, "gen_lens": [len(g) for g in gen], "finish": finish,
                "prefill_s": prefill_s, "step_s": step_s, "total_s": time.perf_counter() - t0,
                "gen_ids": gen}


# --- engine ------------------------------------------------------------------------------------------------------


class BatchedEngine(Engine):
    """Serves the shared API (``backends/api.py``) with a batching policy. One worker thread runs the model; the
    asyncio loop owns the policy (arrivals and dispatch happen on the loop thread, so no locks are needed)."""

    def __init__(self, cfg, mcfg) -> None:
        self.cfg, self.mcfg = cfg, mcfg
        self.policy = make_policy(cfg.policy)
        self.runner = FakeBatchRunner(cfg.fake) if cfg.fake is not None else HfBatchRunner(cfg, mcfg)
        self.served_model = "fake" if cfg.fake is not None else mcfg.id
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="torch")
        self._wake: asyncio.Event | None = None
        self._worker: asyncio.Task | None = None
        self.ready_for_profiling = False
        self.load_info: dict = {}
        self.active = 0
        self.max_in_system = 0
        self.c = {"batches_run": 0, "requests_done": 0, "tokens_generated": 0, "padding_tokens": 0,
                  "idle_slot_tokens": 0, "computed_prefill_tokens": 0, "computed_decode_tokens": 0,
                  "useful_decode_tokens": 0, "prompt_tokens": 0, "batch_errors": 0}
        self.batch_size_hist: dict[int, int] = {}

    # --- worker thread ---------------------------------------------------------------------------------------

    def _load(self) -> None:
        t0 = time.perf_counter()
        self.load_info = dict(self.runner.load())
        warm = prompts.build_messages(WARMUP_SENTENCE, prompts.default_prompt())
        for b in sorted({1, self.policy.max_batch}):  # kernels and allocator warm for the smallest and largest batch
            self.runner.generate([warm] * b, [8] * b)
        if isinstance(self.runner, HfBatchRunner):
            self.runner.sync()
        self.load_info["warm_s"] = time.perf_counter() - t0 - self.load_info.get("load_s", 0.0)
        self.load_info["policy"] = self.cfg.policy.model_dump()
        if self.profile:
            self.make_profiler()  # created on the worker thread, which also ticks and saves it
            self.ready_for_profiling = True
            self.load_info["profile"] = dict(self.profile)
        print(f"hf_batched: {self.served_model} on {self.cfg.device}, policy {policy_desc(self.cfg.policy)}, "
              f"ready after {time.perf_counter() - t0:.1f} s", flush=True)

    # --- engine interface ------------------------------------------------------------------------------------

    async def start(self) -> None:
        await asyncio.get_running_loop().run_in_executor(self.pool, self._load)
        self._wake = asyncio.Event()
        self._worker = asyncio.create_task(self._loop())
        self.ready = True

    async def stop(self) -> None:
        self.ready = False
        if self._worker:
            self._worker.cancel()
        if self.profiler is not None:
            await asyncio.get_running_loop().run_in_executor(self.pool, self.profiler.close)

    def submit(self, job: Job) -> None:
        job.t_enqueue_ns = time.perf_counter_ns()
        self.policy.add(job, time.perf_counter())
        self.max_in_system = max(self.max_in_system, self.policy.waiting() + self.active)
        assert self._wake is not None, "engine not started"
        self._wake.set()

    async def _loop(self) -> None:
        assert self._wake is not None
        while True:
            now = time.perf_counter()
            batch = self.policy.next_batch(now)
            if batch:
                await self._run(batch)
                continue
            dl = self.policy.next_deadline(now)
            self._wake.clear()
            try:
                await asyncio.wait_for(self._wake.wait(), None if dl is None else max(0.0, dl - now))
            except TimeoutError:
                pass

    async def _run(self, batch: list[Job]) -> None:
        loop = asyncio.get_running_loop()
        ended: set[int] = set()

        def end(r: int) -> None:  # on the loop thread
            if r not in ended:
                ended.add(r)
                batch[r].out.put_nowait(_END)

        def emit(r: int, s: str) -> None:
            loop.call_soon_threadsafe(batch[r].emit, s)

        def on_finish(r: int, reason: str, n: int) -> None:
            def fin():
                batch[r].finish_reason, batch[r].n_tokens = reason, n
                end(r)

            loop.call_soon_threadsafe(fin)

        tick = self.profiler.tick if (self.ready_for_profiling and self.profiler) else None
        self.active = len(batch)
        t_start = time.perf_counter_ns()
        res = None
        try:
            res = await loop.run_in_executor(self.pool, lambda: self.runner.generate(
                [j.messages for j in batch], [j.max_tokens for j in batch], emit=emit,
                cancelled=lambda r: batch[r].cancelled, on_finish=on_finish, tick=tick))
        except Exception as e:  # report to this batch's clients, keep serving
            self.c["batch_errors"] += 1
            for j in batch:
                j.error = f"{type(e).__name__}: {e}"
        finally:
            for r in range(len(batch)):
                end(r)
            self.active = 0
        t_end = time.perf_counter_ns()
        b = len(batch)
        self.c["batches_run"] += 1
        self.c["requests_done"] += b
        self.batch_size_hist[b] = self.batch_size_hist.get(b, 0) + 1
        if res is None:
            return
        w = batch_waste(res["prompt_lens"], res["gen_lens"])
        for k in ("padding_tokens", "idle_slot_tokens", "computed_prefill_tokens", "computed_decode_tokens",
                  "useful_decode_tokens"):
            self.c[k] += w[k]
        self.c["tokens_generated"] += sum(res["gen_lens"])
        self.c["prompt_tokens"] += sum(res["prompt_lens"])
        steps = sorted(res["step_s"])
        rec = {"t_start_ns": t_start, "t_end_ns": t_end, "prefill_s": res["prefill_s"],
               "decode_s": sum(res["step_s"]), "step_ms_p50": 1e3 * steps[len(steps) // 2] if steps else None,
               "enqueue_ns": [j.t_enqueue_ns for j in batch], "prompt_lens": res["prompt_lens"],
               "gen_lens": res["gen_lens"], "finish": res["finish"], **w}
        print("batch " + json.dumps(rec), flush=True)

    def device_memory(self) -> dict | None:
        try:
            import torch

            if self.cfg.device == "cuda":
                return {"device": "cuda", "allocated_mb": torch.cuda.memory_allocated() / 2**20,
                        "peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20,
                        "reserved_mb": torch.cuda.memory_reserved() / 2**20}
            if self.cfg.device == "mps":
                return {"device": "mps", "allocated_mb": torch.mps.current_allocated_memory() / 2**20,
                        "driver_mb": torch.mps.driver_allocated_memory() / 2**20}
        except Exception:
            return None
        return None

    def stats(self) -> dict[str, Any]:
        comp = self.c["computed_prefill_tokens"] + self.c["computed_decode_tokens"]
        return {
            "queue_len": self.policy.waiting(), "active_batch_size": self.active, "max_in_system": self.max_in_system,
            **self.c, "requests_cancelled": self.policy.dropped,
            "waste_frac": (self.c["padding_tokens"] + self.c["idle_slot_tokens"]) / comp if comp else None,
            "batch_size_hist": {str(k): v for k, v in sorted(self.batch_size_hist.items())},
            "policy": self.cfg.policy.model_dump(), "policy_desc": policy_desc(self.cfg.policy),
            "gpu_memory": None if self.cfg.fake is not None else self.device_memory(),
            "model": self.served_model, "load": self.load_info,
        }
