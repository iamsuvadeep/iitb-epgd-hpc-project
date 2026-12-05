# P6-AC0(b) (spec v1.6, ADR-013): the P2-P4 load generator, restored VERBATIM from tag `phase-4-done`
# (src/llmserve/loadgen/client.py at that tag) so the httpx vs aiohttp A/B measures the client that produced the
# P2-P4 and P5-session-1 runs. Selected by `loadgen.client: httpx` (workers 1 only). Do not modify: the module
# docstring below is the P4 text and describes this file as it was then.
# ruff: noqa
"""Open-loop replay client (ARCH §4, SPEC §5.1 / §7.1).

**Open loop:** request i is sent at ``t0 + t_offset_s[i]`` whatever happens to earlier requests. A dispatcher sleeps
until each scheduled time and then *spawns* a task for the request; it never awaits a response. That is what makes
queueing delay visible: in a closed loop, a slow server would slow the client down and hide its own queue.

Two details keep the loop truly open:
- **Unlimited connection pool.** httpx limits a client to 100 connections by default; request 101 would then wait for
  a free connection, which is a hidden closed loop. We set no limit, so each in-flight request has its own socket.
- **Work done before t0.** Request bodies are serialised up front, and token counting happens after the run, so the
  event loop does little besides sending and reading streams.
- **No garbage-collector pauses.** CPython's full (generation-2) collection stops the whole process. In a process
  that has imported fastapi/torch/transformers it lasted tens of milliseconds in an ad-hoc ``gc.callbacks``
  check, enough to break the 10 ms send-lag limit (seen in the test suite). So ``replay`` collects once, freezes the
  existing heap and disables the cyclic collector until the run ends. Reference counting still frees almost
  everything; a run allocates only a few MB.

**Timestamps** (``time.perf_counter_ns``, client side, ARCH §4):
- ``t_sched_ns``: t0 + offset (the plan); ``t_send_ns``: just before the request is handed to the socket;
- ``t_first_ns``: first chunk with *non-empty* content (vLLM and our servers open with a role-only chunk whose
  content is ""; it carries no token, so it is not a content chunk);
- ``chunk_times_ns``: arrival of every non-empty content chunk; ``t_last_ns``: the stream's end (``[DONE]``).

**finish_reason** (v1.2, SPEC §5.1): the last non-null ``choices[0].finish_reason`` of the stream (OpenAI and vLLM
send it on the final chunk before ``[DONE]``). Only ``stop`` and ``length`` are recorded; anything else (none sent,
``abort``) is recorded as null, and ``summary.json`` then counts cap hits by n_out instead (``metrics.cap_hit``).

**Send lag** = t_send - t_sched; SPEC §7.1 invalidates a run whose P99 exceeds 10 ms.

**Stall diagnostic.** A monitor coroutine wakes every 5 ms and records each oversleep longer than 5 ms, together with
the CPU time this process used during it. A stall with little CPU time means the OS did not run the process (memory
pressure/swap, other busy processes); a stall full of CPU time means our own code blocked the event loop. Reported
in ``summary.json`` → ``client``. It explains send-lag failures instead of just counting them.

**Early stop (SPEC §7.3: a saturated run "may stop early once P95 TTFT > 5× the SLO"):** with ``early_stop_ttft_s``
set, the run is aborted once ``early_stop_count(n)`` of its n measured requests are *known* to have TTFT above the
bound: they got their first token later than that, or they are still waiting and have already waited longer. Why that
count: numpy's linear-interpolation percentile puts P95 of n values between the order statistics of rank
⌊0.95(n−1)⌋ and the next one (0-based, ascending), so P95 ≥ x(⌊0.95(n−1)⌋). If k = n − ⌊0.95(n−1)⌋ values exceed the
bound, that order statistic does too. So the P95 TTFT of the full measured set, had the run finished, is provably
above the bound: SPEC §7.3's condition, evaluated online. (n = 50 → 4 requests; n = 180 → 10.)
After the abort, unfinished requests are recorded as errors (``aborted: early stop``). ``summary.json``'s P95 TTFT is
computed over *completed* requests only, so it can be below the bound; the runner marks the run failing anyway. (Runs
before this rule used "more than 5 %", one request fewer at n = 50: e.g. ``20261109T110252-5af3e63`` stopped with a
completed-request P95 TTFT of 4.94 s, note 3 of the P2 verifier report.)
"""

from __future__ import annotations

import asyncio
import gc
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

from llmserve.analysis import metrics

NS = 1_000_000_000


def early_stop_count(n_measured: int, q: float = 0.95) -> int:
    """Smallest k such that k measured TTFTs above a bound force the q-quantile (numpy 'linear') above it."""
    return n_measured - math.floor(q * (n_measured - 1))

ABORTED = "aborted: early stop (saturated, SPEC 7.3)"


@dataclass
class _State:
    """Online view used by the early-stop rule."""

    waiting_since: dict[int, int] = field(default_factory=dict)  # i -> t_send of measured requests w/o first token
    slow: set[int] = field(default_factory=set)  # measured requests whose TTFT exceeded the bound
    aborted: bool = False


def new_record(i: int, sample_id: str, t_sched_ns: int, warmup: bool) -> dict:
    return {"i": i, "sample_id": sample_id, "t_sched_ns": t_sched_ns, "t_send_ns": None, "t_first_ns": None,
            "t_last_ns": None, "chunk_times_ns": [], "n_out": None, "finish_reason": None, "status": "error",
            "error": "not sent",
            "output_text": None, "t_asr_ms": None, "warmup": warmup}


async def _one(client: httpx.AsyncClient, url: str, body: bytes, rec: dict, timeout_s: float, st: _State) -> None:
    rec["t_send_ns"] = t_send = time.perf_counter_ns()
    if not rec["warmup"]:
        st.waiting_since[rec["i"]] = t_send
    parts: list[str] = []
    finish = None
    try:
        async with asyncio.timeout(timeout_s):
            async with client.stream("POST", url, content=body,
                                     headers={"content-type": "application/json",
                                              "accept": "text/event-stream"}) as resp:
                if resp.status_code != 200:
                    detail = (await resp.aread()).decode(errors="replace")[:300]
                    raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
                done = False
                async for line in resp.aiter_lines():
                    now = time.perf_counter_ns()
                    if not line.startswith("data:"):
                        continue  # blank separators, SSE comments
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        rec["t_last_ns"] = now
                        done = True
                        break
                    obj = json.loads(payload)
                    if "error" in obj:
                        raise RuntimeError(f"server error: {obj['error']}")
                    choices = obj.get("choices") or []
                    text = (choices[0].get("delta") or {}).get("content") if choices else None
                    fr = choices[0].get("finish_reason") if choices else None
                    if fr is not None:
                        finish = fr
                    if text:  # role-only / empty chunks are not content chunks
                        if rec["t_first_ns"] is None:
                            rec["t_first_ns"] = now
                            st.waiting_since.pop(rec["i"], None)
                        rec["chunk_times_ns"].append(now)
                        parts.append(text)
                if not done:
                    raise RuntimeError("stream ended without [DONE]")
        rec["status"], rec["error"] = "ok", None
        rec["finish_reason"] = finish if finish in ("stop", "length") else None
    except TimeoutError:
        rec["status"], rec["error"] = "timeout", f"no complete response within {timeout_s} s"
    except asyncio.CancelledError:
        rec["status"], rec["error"] = "error", ABORTED
    except Exception as e:  # connection refused/reset, bad SSE, HTTP error
        rec["status"], rec["error"] = "error", f"{type(e).__name__}: {e}"[:500]
    finally:
        st.waiting_since.pop(rec["i"], None)
        rec["output_text"] = "".join(parts) if parts or rec["status"] == "ok" else None
        if rec["status"] != "ok":
            rec["t_last_ns"] = None  # only a complete stream has an end


async def replay(url: str, rows: list[dict], bodies: dict[str, dict], *, n_total: int | None = None,
                 timeout_s: float = 300.0, early_stop_ttft_s: float | None = None, start_delay_s: float = 0.1,
                 on_tick: Callable[[int, int], None] | None = None, diag: dict | None = None) -> list[dict]:
    """Replay a trace open-loop against ``url`` (the /v1/chat/completions endpoint).

    ``rows``: trace body rows (i, t_offset_s, sample_id). ``bodies``: sample_id -> JSON request body.
    Returns one record per row (ARCH §3.5), ``n_out`` still None (filled by ``finalize``).
    """
    n_total = n_total or len(rows)
    k_warm = metrics.warmup_count(n_total)
    n_measured = max(0, n_total - k_warm)
    payload = {r["sample_id"]: json.dumps(bodies[r["sample_id"]], ensure_ascii=False).encode() for r in rows}
    st = _State()
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    timeout = httpx.Timeout(timeout_s, connect=min(30.0, timeout_s))
    records: list[dict] = []
    tasks: list[asyncio.Task] = []
    stop_threshold = early_stop_count(n_measured)  # provable P95 TTFT > bound (see module docstring)

    async def watchdog() -> None:
        bound_ns = int(early_stop_ttft_s * NS)
        while True:
            await asyncio.sleep(0.05)
            now = time.perf_counter_ns()
            st.slow.update(i for i, t in st.waiting_since.items() if now - t > bound_ns)
            for r in records:
                if (not r["warmup"] and r["t_first_ns"] is not None and r["t_send_ns"] is not None
                        and r["t_first_ns"] - r["t_send_ns"] > bound_ns):
                    st.slow.add(r["i"])
            if len(st.slow) >= stop_threshold:
                st.aborted = True
                for t in tasks:
                    t.cancel()
                return

    stalls: list[tuple[float, float, float]] = []  # (t since t0 s, wall ms, cpu ms)

    async def loop_monitor(t0_ns: int) -> None:
        period = 0.005
        while True:
            w0, c0 = time.perf_counter_ns(), time.process_time_ns()
            await asyncio.sleep(period)
            w1, c1 = time.perf_counter_ns(), time.process_time_ns()
            over_ms = (w1 - w0) / 1e6 - period * 1e3
            if over_ms > 5.0:
                stalls.append(((w1 - t0_ns) / NS, round(over_ms, 2), round((c1 - c0) / 1e6, 2)))

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        wd = asyncio.create_task(watchdog()) if early_stop_ttft_s and n_measured else None
        t0 = time.perf_counter_ns() + int(start_delay_s * NS)
        mon = asyncio.create_task(loop_monitor(t0))
        for row in rows:
            t_sched = t0 + int(row["t_offset_s"] * NS)
            rec = new_record(row["i"], row["sample_id"], t_sched, row["i"] < k_warm)
            records.append(rec)
            if st.aborted:
                rec["error"] = ABORTED
                continue
            delay = (t_sched - time.perf_counter_ns()) / NS
            if delay > 0:
                await asyncio.sleep(delay)
            if st.aborted:
                rec["error"] = ABORTED
                continue
            tasks.append(asyncio.create_task(_one(client, url, payload[row["sample_id"]], rec, timeout_s, st)))
            if on_tick:
                on_tick(row["i"], len(rows))
        await asyncio.gather(*tasks, return_exceptions=True)
        mon.cancel()
        if wd:
            wd.cancel()
    if diag is not None:
        worst = sorted(stalls, key=lambda x: -x[1])[:10]
        diag.update({"loop_stalls_over_5ms": len(stalls), "max_stall_ms": max((x[1] for x in stalls), default=0.0),
                     "worst_stalls": [{"t_s": round(t, 3), "wall_ms": w, "cpu_ms": c} for t, w, c in worst],
                     "note": "stall = event-loop oversleep > 5 ms; low cpu_ms => process not scheduled by the OS"})
    for rec in records:
        rec["early_stopped"] = st.aborted  # removed by finalize; tells the runner
    return records


async def back_to_back(url: str, rows: list[dict], bodies: dict[str, dict], *, timeout_s: float = 300.0,
                       diag: dict | None = None, on_tick: Callable[[int, int], None] | None = None) -> list[dict]:
    """Service-time mode (SPEC §7.5 step 1, ARCH §4 exception): send request i+1 only after request i's response has
    fully arrived (or failed), so the server never has two requests at once. **Not a load test.**

    ``t_sched_ns`` is the moment the client is free to send (the previous request's end), so send lag measures only
    the client's own overhead. The caller sets ``warmup`` on ``rows`` (key ``warmup``) explicitly.
    """
    payload = {r["sample_id"]: json.dumps(bodies[r["sample_id"]], ensure_ascii=False).encode() for r in rows}
    st = _State()
    records: list[dict] = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=min(30.0, timeout_s))) as client:
        for row in rows:
            rec = new_record(row["i"], row["sample_id"], time.perf_counter_ns(), bool(row["warmup"]))
            records.append(rec)
            await _one(client, url, payload[row["sample_id"]], rec, timeout_s, st)
            if on_tick:
                on_tick(row["i"], len(rows))
    if diag is not None:
        diag.update({"mode": "back_to_back", "note": "requests sent one after another; never a load test"})
    for rec in records:
        rec["early_stopped"] = False
    return records


def run_back_to_back(url: str, rows: list[dict], bodies: dict[str, dict], **kw) -> list[dict]:
    """Synchronous wrapper around ``back_to_back`` (the GC is paused as in ``run``)."""
    was_enabled = gc.isenabled()
    gc.collect()
    gc.freeze()
    gc.disable()
    try:
        return asyncio.run(back_to_back(url, rows, bodies, **kw))
    finally:
        gc.unfreeze()
        if was_enabled:
            gc.enable()


def finalize(records: list[dict], count_tokens: Callable[[str], int]) -> tuple[list[dict], bool]:
    """Count output tokens (re-tokenising the text, SPEC §5.1) and apply the empty-completion rule.

    Returns (records ready for requests.jsonl, early_stopped).
    """
    flags = [r.pop("early_stopped", False) for r in records]  # a list, not any(): pop from every record
    early = any(flags)
    for r in records:
        if r["status"] == "ok":
            r["n_out"] = count_tokens(r["output_text"] or "")
            if r["n_out"] == 0:
                r["status"], r["error"] = "error", "empty completion"
                r["t_last_ns"] = None
        elif r["output_text"]:
            r["n_out"] = count_tokens(r["output_text"])  # partial output of a failed request (informational)
    return records, early


def run(url: str, rows: list[dict], bodies: dict[str, dict], **kw) -> list[dict]:
    """Synchronous wrapper around ``replay``, with the cyclic GC paused for the duration of the run."""
    was_enabled = gc.isenabled()
    gc.collect()
    gc.freeze()  # move everything alive now out of the collector's view
    gc.disable()
    try:
        return asyncio.run(replay(url, rows, bodies, **kw))
    finally:
        gc.unfreeze()
        if was_enabled:
            gc.enable()
