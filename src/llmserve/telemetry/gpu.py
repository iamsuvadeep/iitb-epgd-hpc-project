"""Device telemetry sampler (SPEC §8.3), run as its own OS process (ARCH §4).

    python -m llmserve.telemetry.gpu --out gpu.csv --hz 5 [--pid SERVER_PID] [--stats-url URL]

It appends one CSV row per sample until it receives SIGTERM/SIGINT. Sources, tried in this order:

1. **NVML** (``pynvml``): per-GPU utilisation, memory-controller utilisation, memory used/total, power, SM clock,
   and (v1.3, SPEC 8.3 SHOULD) temperature and the active clock-throttle reasons (NVML bitmask, see
   ``throttle_names``), so that a slow card can be explained (P3: two T4s at 735 vs 1125 MHz under the same power).
2. **nvidia-smi** (when NVML cannot initialise): the same fields from one ``--query-gpu`` call per sample.
3. **mac fallback** (no NVIDIA GPU): macOS exposes no GPU utilisation without root, so we record what we can:
   host CPU %, host memory used, the server process's RSS + CPU %, and MPS memory as reported by the backend's
   ``/stats`` (``torch.mps.current_allocated_memory`` / ``driver_allocated_memory`` live only inside the server
   process, so they cannot be read from here directly).

Every row has the same columns; fields a source cannot provide are empty. ``t_ns`` is ``time.perf_counter_ns``, which
is system-wide monotonic on macOS and Linux, so it lines up with the load generator's request timestamps.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

COLUMNS = ["t_ns", "t_unix", "source", "device", "gpu_util_pct", "mem_util_pct", "mem_used_mb", "mem_total_mb",
           "power_w", "sm_clock_mhz", "cpu_util_pct", "host_mem_used_mb", "proc_rss_mb", "proc_cpu_pct",
           "mps_alloc_mb", "mps_driver_mb", "temp_c", "throttle_reasons"]
MB = 1024 * 1024
SMI_FIELDS = ("index,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,"
              "temperature.gpu,clocks_throttle_reasons.active")
# NVML clock-throttle ("clocks event") reason bits (nvml.h, nvmlClocksThrottleReason*)
THROTTLE_BITS = {0x1: "gpu_idle", 0x2: "applications_clocks_setting", 0x4: "sw_power_cap", 0x8: "hw_slowdown",
                 0x10: "sync_boost", 0x20: "sw_thermal_slowdown", 0x40: "hw_thermal_slowdown",
                 0x80: "hw_power_brake_slowdown", 0x100: "display_clock_setting"}


def throttle_names(mask: int | None) -> list[str]:
    """Names of the throttle-reason bits set in an NVML bitmask (low bit first)."""
    if not mask:
        return []
    return [name for bit, name in sorted(THROTTLE_BITS.items()) if int(mask) & bit]


def _mask(x) -> int | None:
    s = str(x).strip() if x is not None else ""
    try:
        return int(s, 16) if s.lower().startswith("0x") else int(float(s))
    except ValueError:  # "[N/A]", "[Not Supported]", ""
        return None


def _num(x) -> float | None:
    try:
        v = float(str(x).strip())
    except (TypeError, ValueError):  # "[N/A]", "[Not Supported]", ""
        return None
    return v if math.isfinite(v) else None


class NvmlSampler:
    source = "nvml"

    def __init__(self, nvml=None) -> None:
        if nvml is None:
            import pynvml as nvml
        self.nvml = nvml
        nvml.nvmlInit()
        self.handles = [nvml.nvmlDeviceGetHandleByIndex(i) for i in range(nvml.nvmlDeviceGetCount())]
        if not self.handles:
            raise RuntimeError("NVML found no GPU")

    def sample(self) -> list[dict]:
        n, rows = self.nvml, []
        for i, h in enumerate(self.handles):
            u, m = n.nvmlDeviceGetUtilizationRates(h), n.nvmlDeviceGetMemoryInfo(h)
            try:
                power = n.nvmlDeviceGetPowerUsage(h) / 1000.0  # mW -> W
            except Exception:
                power = None
            rows.append({"device": i, "gpu_util_pct": u.gpu, "mem_util_pct": u.memory, "mem_used_mb": m.used / MB,
                         "mem_total_mb": m.total / MB, "power_w": power,
                         "sm_clock_mhz": n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM),
                         "temp_c": self._temp(h), "throttle_reasons": self._throttle(h)})
        return rows

    def _temp(self, h):
        try:
            return self.nvml.nvmlDeviceGetTemperature(h, self.nvml.NVML_TEMPERATURE_GPU)
        except Exception:
            return None

    def _throttle(self, h):
        for name in ("nvmlDeviceGetCurrentClocksThrottleReasons", "nvmlDeviceGetCurrentClocksEventReasons"):
            try:
                return int(getattr(self.nvml, name)(h))
            except Exception:
                continue
        return None


class NvidiaSmiSampler:
    source = "nvidia-smi"

    def __init__(self, run=subprocess.run) -> None:
        self.run = run
        if not self.sample():
            raise RuntimeError("nvidia-smi returned no GPU")

    def sample(self) -> list[dict]:
        out = self.run(["nvidia-smi", f"--query-gpu={SMI_FIELDS}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True, timeout=5).stdout
        return parse_smi(out)


def parse_smi(text: str) -> list[dict]:
    rows = []
    for line in text.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) not in (7, 9):  # 7 = the pre-v1.3 query (no temperature / throttle reasons)
            continue
        rows.append({"device": int(f[0]), "gpu_util_pct": _num(f[1]), "mem_util_pct": _num(f[2]),
                     "mem_used_mb": _num(f[3]), "mem_total_mb": _num(f[4]), "power_w": _num(f[5]),
                     "sm_clock_mhz": _num(f[6]), "temp_c": _num(f[7]) if len(f) == 9 else None,
                     "throttle_reasons": _mask(f[8]) if len(f) == 9 else None})
    return rows


class MacSampler:
    source = "mac"

    def __init__(self, pid: int | None = None, stats_url: str | None = None) -> None:
        import psutil

        self.psutil = psutil
        psutil.cpu_percent(None)  # prime: the first call has no interval to measure
        self.proc = None
        if pid:
            try:
                self.proc = psutil.Process(pid)
                self.proc.cpu_percent(None)
            except psutil.Error:
                self.proc = None
        self.stats_url = stats_url
        self.http = None
        if stats_url:
            import httpx

            self.http = httpx.Client(timeout=0.5)

    def sample(self) -> list[dict]:
        ps = self.psutil
        row = {"device": 0, "cpu_util_pct": ps.cpu_percent(None),
               "host_mem_used_mb": (ps.virtual_memory().total - ps.virtual_memory().available) / MB}
        if self.proc is not None:
            try:
                row["proc_rss_mb"] = self.proc.memory_info().rss / MB
                row["proc_cpu_pct"] = self.proc.cpu_percent(None)
            except ps.Error:
                self.proc = None
        if self.http is not None:
            try:
                mem = (self.http.get(self.stats_url).json().get("gpu_memory") or {})
                row["mps_alloc_mb"] = _num(mem.get("allocated_mb"))
                row["mps_driver_mb"] = _num(mem.get("driver_mb"))
            except Exception:
                pass  # server busy or gone: leave empty, never stall the sampler
        return [row]


def select_sampler(pid: int | None = None, stats_url: str | None = None):
    try:
        return NvmlSampler()
    except Exception:
        pass
    if shutil.which("nvidia-smi"):
        try:
            return NvidiaSmiSampler()
        except Exception:
            pass
    return MacSampler(pid, stats_url)


def run_sampler(out: Path, hz: float, sampler, stop=lambda: False, max_samples: int | None = None) -> int:
    """Sample at ``hz`` (absolute schedule, no drift) into ``out`` until ``stop()``; returns samples written."""
    period_ns = int(1e9 / hz)
    n = 0
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        f.flush()
        t_next = time.perf_counter_ns()
        while not stop() and (max_samples is None or n < max_samples):
            t = time.perf_counter_ns()
            for row in sampler.sample():
                w.writerow({"t_ns": t, "t_unix": f"{time.time():.3f}", "source": sampler.source, **row})
            f.flush()
            n += 1
            t_next += period_ns
            delay = (t_next - time.perf_counter_ns()) / 1e9
            if delay > 0:
                time.sleep(delay)
            else:
                t_next = time.perf_counter_ns()  # fell behind: re-anchor instead of bursting
    return n


def device_index(device: str | None) -> str | None:
    """NVML device index (as written in gpu.csv) of a torch device string: "cuda" -> "0", "cuda:1" -> "1".
    None for non-CUDA devices (the Mac fallback has one row per sample, nothing to select). Assumes
    CUDA_VISIBLE_DEVICES is unset, so CUDA ordinals equal NVML indices (true for every run we launch)."""
    if not device or not device.startswith("cuda"):
        return None
    return device.split(":", 1)[1] if ":" in device else "0"


def summarize_csv(path: str | Path, t_from_ns: int | None = None, t_to_ns: int | None = None,
                  devices: list[str] | None = None) -> dict | None:
    """Aggregate gpu.csv (optionally over a time window) for summary.json's ``gpu`` field.

    ``devices``: aggregate only these device indices (the GPU the backend runs on). Without it every device in the
    file is averaged together, which on a multi-GPU machine dilutes the means with idle GPUs (P3: 2xT4)."""
    p = Path(path)
    if not p.exists():
        return None
    with open(p) as f:
        rows = list(csv.DictReader(f))
    if devices is not None:
        rows = [r for r in rows if r["device"] in set(devices)]
    if not rows:
        return {"source": None, "n_samples": 0}
    all_t = sorted({int(r["t_ns"]) for r in rows})
    if t_from_ns is not None or t_to_ns is not None:
        lo, hi = t_from_ns or all_t[0], t_to_ns or all_t[-1]
        rows = [r for r in rows if lo <= int(r["t_ns"]) <= hi] or rows
    ts = sorted({int(r["t_ns"]) for r in rows})
    span = (all_t[-1] - all_t[0]) / 1e9

    def col(name):
        return [v for v in (_num(r.get(name)) for r in rows) if v is not None]

    def mean(xs):
        return sum(xs) / len(xs) if xs else None

    masks = [m for m in (_mask(r.get("throttle_reasons")) for r in rows) if m is not None]
    share = None
    if masks:
        share = {}
        for bit, name in sorted(THROTTLE_BITS.items()):
            k = sum(1 for m in masks if m & bit)
            if k:
                share[name] = k / len(masks)

    return {
        "source": rows[0]["source"],
        "n_samples": len(all_t),
        "achieved_hz": (len(all_t) - 1) / span if span > 0 else None,
        "window_samples": len(ts),
        "devices": sorted({r["device"] for r in rows}),
        "gpu_util_mean_pct": mean(col("gpu_util_pct")),
        "mem_util_mean_pct": mean(col("mem_util_pct")),
        "mem_used_peak_mb": max(col("mem_used_mb"), default=None),
        "power_mean_w": mean(col("power_w")),
        "sm_clock_mean_mhz": mean(col("sm_clock_mhz")),
        "cpu_util_mean_pct": mean(col("cpu_util_pct")),
        "proc_rss_peak_mb": max(col("proc_rss_mb"), default=None),
        "mps_alloc_peak_mb": max(col("mps_alloc_mb"), default=None),
        "mps_driver_peak_mb": max(col("mps_driver_mb"), default=None),
        "temp_mean_c": mean(col("temp_c")),
        "temp_peak_c": max(col("temp_c"), default=None),
        "throttle_share": share,  # share of samples with each throttle reason active (v1.3)
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="device telemetry sampler (writes CSV until SIGTERM)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hz", type=float, default=5.0)
    ap.add_argument("--pid", type=int, default=None, help="server process to watch (mac fallback)")
    ap.add_argument("--stats-url", default=None, help="backend /stats URL for MPS memory (mac fallback)")
    args = ap.parse_args(argv)
    stopping = False

    def on_signal(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    sampler = select_sampler(args.pid, args.stats_url)
    print(f"telemetry: source={sampler.source} hz={args.hz} pid={os.getpid()}", flush=True)
    run_sampler(Path(args.out), args.hz, sampler, stop=lambda: stopping)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
