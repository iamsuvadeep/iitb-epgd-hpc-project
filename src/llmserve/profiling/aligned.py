"""One profiler window across several server processes, opened at one wall-clock instant (P7; P6 handover).

**Why.** In P6 the ASR server armed its own window 30 s after its first Whisper call, and vLLM's window was opened
30 s after vLLM had seen its first request. The two windows were each a few seconds long and started at different
moments, so the traces overlapped by 0 / 135 / 39 ms, too little to compare GPU time per process (H7).

**How.** Every server taking part exposes ``POST /start_profile`` and ``POST /stop_profile`` (vLLM natively; our ASR
server in its ``remote`` profile mode). The runner calls :func:`aligned_window` in one thread at the start of the
load. It sleeps until ``t_load_start + start_s``, then sends every ``/start_profile`` at once (one thread per
target, so a slow server cannot delay the others), and every ``/stop_profile`` at ``t_load_start + start_s +
duration_s``. A server opens its window at its next step boundary: vLLM between engine steps (~40 ms), the ASR
server between Whisper calls (≤ ~1 s). The send and acknowledge times are recorded in the run directory
(``profile_window.json``), together with the window that all targets have in common (``overlap_s``).
"""

from __future__ import annotations

import threading
import time


def _http_post(url: str) -> None:
    import httpx

    httpx.post(url, timeout=300).raise_for_status()  # writing a trace can take a while


def _fanout(targets: dict[str, str], path: str, res: dict, key: str, post, now) -> None:
    def one(name: str, base: str) -> None:
        r = res[name]
        r[f"{key}_sent_unix"] = now()
        try:
            post(base + path)
            r[f"{key}_ack_unix"] = now()
        except Exception as e:  # never break the run: record it, the run just lacks that trace
            r["error"] = (r["error"] + "; " if r["error"] else "") + f"{key}: {type(e).__name__}: {e}"[:300]

    ths = [threading.Thread(target=one, args=(n, b), daemon=True) for n, b in targets.items()]
    for t in ths:
        t.start()
    for t in ths:
        t.join()


def aligned_window(targets: dict[str, str], *, start_s: float, duration_s: float, t_load_start_unix: float,
                   post=_http_post, now=time.time, sleep=time.sleep) -> dict:
    """Open and close one profiler window on every target (name -> base URL) at the same instants. Blocking."""
    t_open = t_load_start_unix + start_s
    t_close = t_open + duration_s
    res = {n: {"base": b, "start_sent_unix": None, "start_ack_unix": None, "stop_sent_unix": None,
               "stop_ack_unix": None, "error": None} for n, b in targets.items()}
    sleep(max(0.0, t_open - now()))
    _fanout(targets, "/start_profile", res, "start", post, now)
    sleep(max(0.0, t_close - now()))
    _fanout(targets, "/stop_profile", res, "stop", post, now)
    ok = all(r["error"] is None and r["start_ack_unix"] is not None for r in res.values())
    overlap = (min(r["stop_sent_unix"] for r in res.values()) - max(r["start_ack_unix"] for r in res.values())
               if ok and res else None)
    return {"scheduled_open_unix": t_open, "scheduled_close_unix": t_close, "start_s": start_s,
            "duration_s": duration_s, "t_load_start_unix": t_load_start_unix, "targets": res,
            "overlap_s": overlap,
            "rule": "every /start_profile sent at t_load_start + start_s, every /stop_profile duration_s later; "
                    "overlap_s = earliest stop sent - latest start acknowledged (the common window, an upper bound "
                    "on what both traces can cover)"}


def start_thread(targets: dict[str, str], *, start_s: float, duration_s: float,
                 t_load_start_unix: float | None = None) -> tuple[threading.Thread, dict]:
    out: dict = {}
    t0 = time.time() if t_load_start_unix is None else t_load_start_unix

    def run() -> None:
        out.update(aligned_window(targets, start_s=start_s, duration_s=duration_s, t_load_start_unix=t0))

    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th, out
