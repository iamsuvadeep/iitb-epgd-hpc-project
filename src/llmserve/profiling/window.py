"""Short ``torch.profiler`` windows (SPEC §8.1): bounded trace files, CPU everywhere, CUDA kernels when available.

Two ways to use it:

- ``with ProfileWindow(out_dir, "name"): ...`` profiles the block and writes ``<out_dir>/<name>.pt.trace.json``
  (Chrome trace format: open in Perfetto / chrome://tracing; HTA reads it on GPU, P3).
- ``TimedProfiler(out_dir, start_s, duration_s)`` for a server under load: call ``tick()`` from the thread doing the
  work (e.g. once per decode step). It starts the profiler on the first tick after ``start_s`` and stops and saves on
  the first tick after ``start_s + duration_s``, so the file covers one short window of steady-state serving.

On MPS there is no device activity to record. Profiling captures the CPU side (aten ops, MPS kernel dispatch), which
is enough to check the helper and see the per-token host overhead; GPU kernel timings come from the T4 (P3). Before
the trace is written, the device is synchronised so queued GPU work is attributed to the window (ARCH §4).

The trace directory is not cleared here; per CLAUDE.md the runner clears it before each profiled run.
"""

from __future__ import annotations

import time
from pathlib import Path


def _activities():
    import torch
    from torch.profiler import ProfilerActivity

    acts = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        acts.append(ProfilerActivity.CUDA)
    return acts


def _sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif torch.backends.mps.is_available():
        torch.mps.synchronize()


class ProfileWindow:
    def __init__(self, out_dir: str | Path, name: str = "window") -> None:
        self.path = Path(out_dir) / f"{name}.pt.trace.json"
        self.prof = None

    def __enter__(self) -> ProfileWindow:
        from torch.profiler import profile

        self.path.parent.mkdir(parents=True, exist_ok=True)
        _sync()
        self.prof = profile(activities=_activities(), record_shapes=True)
        self.prof.__enter__()
        return self

    def __exit__(self, *exc) -> None:
        _sync()
        self.prof.__exit__(*exc)
        self.prof.export_chrome_trace(str(self.path))


class TimedProfiler:
    """``start_s``/``duration_s`` count from construction, or (``arm_on_first_tick=True``, used by the servers) from
    the first tick, i.e. the first decoded token of the first request, so model loading and idle time before the
    load starts do not shift the window. ``gzip_output`` compresses the saved trace (HTA reads ``.json.gz``)."""

    def __init__(self, out_dir: str | Path, start_s: float, duration_s: float, name: str = "serving",
                 arm_on_first_tick: bool = False, gzip_output: bool = False, log=None) -> None:
        self.window = ProfileWindow(out_dir, name)
        self.t0 = None if arm_on_first_tick else time.perf_counter()
        self.start_s, self.stop_s = start_s, start_s + duration_s
        self.state = "waiting"  # -> "recording" -> "done"
        self.gzip_output, self.log = gzip_output, log
        self.ticks_in_window = 0
        self.path: Path | None = None

    def tick(self) -> None:
        if self.state == "done":
            return
        now = time.perf_counter()
        if self.t0 is None:
            self.t0 = now
        t = now - self.t0
        if self.state == "waiting" and t >= self.start_s:
            self.window.__enter__()
            self.state = "recording"
            self._begin_step()
            if self.log:
                self.log(f"profiler: window opened at t={t:.3f} s after the first token")
        elif self.state == "recording":
            self.ticks_in_window += 1
            self._end_step()
            if t >= self.stop_s:
                self._save(t)
            else:
                self._begin_step()

    def _begin_step(self) -> None:
        """Open a ``ProfilerStep#N`` range: one per token (decode step), as torch.profiler does with a schedule.
        HTA and the per-step analysis use these ranges; without a schedule torch records none."""
        from torch.profiler import record_function

        self._step = record_function(f"ProfilerStep#{self.ticks_in_window}")
        self._step.__enter__()

    def _end_step(self) -> None:
        if getattr(self, "_step", None) is not None:
            self._step.__exit__(None, None, None)
            self._step = None

    def _save(self, t: float | None = None) -> None:
        self._end_step()
        self.window.__exit__(None, None, None)
        self.state = "done"
        self.path = self.window.path
        if self.gzip_output:
            import gzip
            import shutil

            gz = self.path.with_name(self.path.name + ".gz")
            with open(self.path, "rb") as src, gzip.open(gz, "wb", compresslevel=6) as dst:
                shutil.copyfileobj(src, dst)
            self.path.unlink()
            self.path = gz
        if self.log:
            when = f" at t={t:.3f} s" if t is not None else " (server stopping)"
            self.log(f"profiler: window closed{when}, {self.ticks_in_window} tokens inside, saved {self.path.name}")

    def close(self) -> None:
        """Save a window that is still open (e.g. the server stops early)."""
        if self.state == "recording":
            self._save()


class RemoteWindow:
    """A window opened and closed by explicit calls (P7: the runner's aligned ``/start_profile`` /
    ``/stop_profile``), not by elapsed time. ``step()`` marks one unit of work (one Whisper call) as a
    ``ProfilerStep#N`` range while recording. Call all three from the thread that does the GPU work. The wall-clock
    open/close times are kept for ``/stats``."""

    def __init__(self, out_dir: str | Path, name: str = "asr", gzip_output: bool = True, log=None) -> None:
        self.inner = TimedProfiler(out_dir, 0.0, 1e12, name=name, gzip_output=gzip_output, log=log)
        self.opened_unix: float | None = None
        self.closed_unix: float | None = None

    @property
    def state(self) -> str:
        return self.inner.state

    def open(self) -> None:
        if self.inner.state != "waiting":
            return
        self.inner.window.__enter__()
        self.inner.state = "recording"
        self.opened_unix = time.time()
        self.inner._begin_step()

    def step(self) -> None:
        if self.inner.state == "recording":
            self.inner.ticks_in_window += 1
            self.inner._end_step()
            self.inner._begin_step()

    def close(self) -> None:
        if self.inner.state == "recording":
            self.closed_unix = time.time()
            self.inner._save()

    def info(self) -> dict:
        return {"state": self.inner.state, "opened_unix": self.opened_unix, "closed_unix": self.closed_unix,
                "steps": self.inner.ticks_in_window, "path": self.inner.path.name if self.inner.path else None}
