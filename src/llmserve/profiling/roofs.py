"""Roof microbenchmarks (SPEC §8.4, P3-AC2): measured device-memory bandwidth and FP16 matmul throughput.

A roofline needs two ceilings *of the GPU we actually use*, measured in the same session as the experiments:

- **Memory bandwidth (GB/s).** ``copy``: ``dst.copy_(src)`` on a large FP16 tensor (default 1 GiB, far larger than the
  T4's 4 MB L2, so every byte goes to DRAM). A copy reads and writes each byte, so bytes moved = 2 × size. ``read``:
  ``src.sum()``, which streams the tensor once (bytes = size) and writes almost nothing. Batch-1 decode mostly *reads*
  weights, so ``read`` is the closer model of it; both are reported, and ``copy`` is the primary roof for H1 (the
  usual "STREAM copy" convention).
- **FP16 matmul (TFLOP/s).** ``A @ B`` with square FP16 matrices; FLOPs = 2·M·N·K. On a T4 this runs on tensor cores.
  The best size is the roof.

Timing (ARCH §4): the device is synchronised before reading the clock at the start and at the end of each timed
block of ``iters`` iterations, so queued GPU work is never mis-attributed. Warm-up iterations come first (cuBLAS
heuristics, allocator, clocks). Each benchmark has ``repeats`` timed blocks (SPEC §7.1: ≥ 3); we report every repeat
plus median, min and max.

Nominal T4 values (datasheet, for comparison only, never used as a roof): 320 GB/s, 65 TFLOP/s FP16 tensor.

**Sustained card test (v1.7, SPEC 8.4, ADR-014; ``--sustained``).** The burst matmul above finishes in well under a
second, before the T4's software power cap (70 W) pulls the clock down, so every card measures ~41-43 TFLOP/s. Under
real load the cards differ by up to 2x (busy SM clock 540-1005 MHz). The sustained test runs back-to-back FP16 matmuls
(n = 8192) for >= 60 s on **every** visible GPU, one after the other, while the telemetry process samples NVML at
10 Hz. Recorded per GPU (ARCH 5): ``device``, ``uuid``, ``duration_s``, ``tflops`` (FLOPs done / synchronised wall
time), and the medians over the window of busy SM clock, power and temperature, plus the throttle reasons active in a
majority of samples (``throttle_share`` gives every reason's share). The sustained clock is the card's identifier in
every capacity table and figure.
"""

from __future__ import annotations

import json
import statistics
import time

NOMINAL = {"Tesla T4": {"bandwidth_gbps": 320.0, "fp16_tflops": 65.0}}


def pick_device(device: str = "auto") -> str:
    import torch

    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str) -> None:
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _time(fn, device: str, iters: int) -> float:
    """Seconds per iteration of ``fn``, synchronised before and after the block."""
    sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync(device)
    return (time.perf_counter() - t0) / iters


def _stats(vals: list[float]) -> dict:
    return {"repeats": vals, "median": statistics.median(vals), "min": min(vals), "max": max(vals)}


def bench_copy(device: str, size_mib: int, iters: int, repeats: int, warmup: int) -> dict:
    import torch

    n = size_mib * 2**20 // 2  # fp16 elements
    src = torch.empty(n, dtype=torch.float16, device=device).normal_()
    dst = torch.empty_like(src)
    nbytes = src.numel() * src.element_size()

    def copy():
        dst.copy_(src)

    def read():
        src.sum()

    for _ in range(warmup):
        copy()
        read()
    tc = [_time(copy, device, iters) for _ in range(repeats)]
    tr = [_time(read, device, iters) for _ in range(repeats)]
    return {
        "copy": {"bytes_per_iter": 2 * nbytes, "size_bytes": nbytes, "iters": iters, "s_per_iter": _stats(tc),
                 "gbps": _stats([2 * nbytes / t / 1e9 for t in tc]),
                 "rule": "bytes moved = 2 x size (each byte read once and written once)"},
        "read": {"bytes_per_iter": nbytes, "size_bytes": nbytes, "iters": iters, "s_per_iter": _stats(tr),
                 "gbps": _stats([nbytes / t / 1e9 for t in tr]),
                 "rule": "bytes moved = size (src.sum(): one streaming read)"},
    }


def bench_matmul(device: str, sizes: list[int], iters: int, repeats: int, warmup: int) -> dict:
    import torch

    out = {}
    for n in sizes:
        a = torch.randn(n, n, dtype=torch.float16, device=device)
        b = torch.randn(n, n, dtype=torch.float16, device=device)

        def mm(a=a, b=b):
            torch.matmul(a, b)

        for _ in range(warmup):
            mm()
        ts = [_time(mm, device, iters) for _ in range(repeats)]
        flops = 2 * n**3
        out[str(n)] = {"m": n, "n": n, "k": n, "flops_per_iter": flops, "iters": iters, "s_per_iter": _stats(ts),
                       "tflops": _stats([flops / t / 1e12 for t in ts])}
    return out


def measure(device: str = "auto", *, copy_mib: int | None = None, sizes: list[int] | None = None,
            repeats: int = 3, iters: int | None = None, warmup: int = 5) -> dict:
    """Run both roofs. Defaults scale with the device so a CPU/MPS dev check stays quick."""
    import torch

    device = pick_device(device)
    big = device == "cuda"
    copy_mib = copy_mib or (1024 if big else 256)
    sizes = sizes or ([2048, 4096, 8192] if big else [1024, 2048])
    iters = iters or (20 if big else 5)
    name = torch.cuda.get_device_name(0) if device == "cuda" else device
    mem = bench_copy(device, copy_mib, iters, repeats, warmup)
    mm = bench_matmul(device, sizes, iters, repeats, warmup)
    best = max(mm.values(), key=lambda r: r["tflops"]["median"])
    res = {
        "device": device, "device_name": name, "dtype": "float16", "repeats": repeats, "warmup_iters": warmup,
        "memory": mem, "matmul": mm,
        "roofs": {
            "bandwidth_gbps": mem["copy"]["gbps"]["median"],
            "bandwidth_rule": "median over repeats of the large-copy bandwidth (primary roof)",
            "read_bandwidth_gbps": mem["read"]["gbps"]["median"],
            "fp16_tflops": best["tflops"]["median"], "fp16_tflops_size": best["m"],
            "fp16_rule": "best matrix size, median over repeats",
            "ridge_flop_per_byte": best["tflops"]["median"] * 1e12 / (mem["copy"]["gbps"]["median"] * 1e9),
        },
        "nominal": NOMINAL.get(name),
    }
    if device == "cuda":
        res["torch_cuda_peak_allocated_mb"] = torch.cuda.max_memory_allocated() / 2**20
    return res


# --- sustained card test (v1.7, SPEC 8.4) ----------------------------------------------------------------------

SUSTAINED_MIN_S = 60.0  # SPEC 8.4: >= 60 s of continuous matmul per GPU
SUSTAINED_N = 8192


def sustained_devices(device: str, cuda_count: int | None = None) -> list[str]:
    """Every visible GPU for ``cuda`` (``cuda:0``, ``cuda:1``, ...); otherwise the one dev device."""
    if device != "cuda":
        return [device]
    if cuda_count is None:
        import torch

        cuda_count = torch.cuda.device_count()
    return [f"cuda:{i}" for i in range(cuda_count)]


def sustained_matmul(device: str, *, duration_s: float = SUSTAINED_MIN_S, n: int = SUSTAINED_N,
                     chunk: int = 8) -> dict:
    """Back-to-back ``n``x``n`` FP16 matmuls on ``device`` for at least ``duration_s``. The device is synchronised
    before the clock starts and after every ``chunk`` matmuls (the loop condition reads the clock only then), so the
    measured time covers exactly the queued work. TFLOP/s = iters x 2n^3 / wall time."""
    import torch

    dtype = torch.float16 if device.startswith(("cuda", "mps")) else torch.float32  # CPU fp16 matmul is emulated
    a = torch.randn(n, n, dtype=dtype, device=device)
    b = torch.randn(n, n, dtype=dtype, device=device)
    iters = 0
    sync(device)
    t_from = time.perf_counter_ns()
    while True:
        for _ in range(chunk):
            torch.matmul(a, b)
        iters += chunk
        sync(device)
        t = time.perf_counter_ns()
        if (t - t_from) / 1e9 >= duration_s:
            break
    dur = (t - t_from) / 1e9
    return {"n": n, "dtype": str(dtype).replace("torch.", ""), "iters": iters, "duration_s": dur,
            "tflops": iters * 2 * n**3 / dur / 1e12, "t_from_ns": t_from, "t_to_ns": t}


def sustained_stats(rows: list[dict], *, device, t_from_ns: int, t_to_ns: int) -> dict:
    """Medians of the telemetry samples of ``device`` inside [t_from, t_to] (gpu.csv rows as dicts of strings)."""
    from llmserve.telemetry import gpu

    dev = str(device)
    win = [r for r in rows if str(r.get("device")) == dev and t_from_ns <= int(r["t_ns"]) <= t_to_ns]

    def med(name):
        xs = [v for v in (gpu._num(r.get(name)) for r in win) if v is not None]
        return statistics.median(xs) if xs else None

    masks = [m for m in (gpu._mask(r.get("throttle_reasons")) for r in win) if m is not None]
    share = {}
    for bit, name in sorted(gpu.THROTTLE_BITS.items()):
        k = sum(1 for m in masks if m & bit)
        if k:
            share[name] = k / len(masks)
    return {"n_samples": len(win), "sm_clock_mhz_p50": med("sm_clock_mhz"), "power_w_p50": med("power_w"),
            "temp_c_p50": med("temp_c"), "throttle_reasons": [k for k, v in share.items() if v > 0.5],
            "throttle_share": share}


def _torch_uuid(device: str) -> str | None:
    """The UUID torch reports for a CUDA device (cross-check of the NVML index mapping); None elsewhere."""
    if not device.startswith("cuda"):
        return None
    try:
        import torch

        return str(torch.cuda.get_device_properties(torch.device(device)).uuid)
    except Exception:
        return None


def _read_csv(path) -> list[dict]:
    import csv

    with open(path) as f:
        return list(csv.DictReader(f))


# --- saved as a run (P3-AC2) ---------------------------------------------------------------------------------

def validate_roofs_dir(run_dir) -> dict:
    """A roofs run directory: schema-valid meta.json + roofs.json with all three roofs and >= 3 repeats each."""
    from pathlib import Path

    from llmserve import schema

    p = Path(run_dir)
    meta = schema.validate_meta(json.loads((p / "meta.json").read_text()))
    r = json.loads((p / "roofs.json").read_text())
    if r["run_id"] != meta.run_id:
        raise ValueError("roofs.json run_id differs from meta.json")
    blocks = [r["memory"]["copy"]["gbps"], r["memory"]["read"]["gbps"]] + [m["tflops"] for m in r["matmul"].values()]
    if any(len(b["repeats"]) < 3 for b in blocks):
        raise ValueError("every roof needs >= 3 repeats (SPEC 7.1)")
    for k in ("bandwidth_gbps", "read_bandwidth_gbps", "fp16_tflops"):
        if not r["roofs"][k] or r["roofs"][k] <= 0:
            raise ValueError(f"roofs.{k} missing")
    for e in r.get("sustained") or []:  # v1.7 (ARCH 5)
        missing = {"device", "uuid", "duration_s", "tflops", "sm_clock_mhz_p50", "power_w_p50", "temp_c_p50",
                   "throttle_reasons"} - set(e)
        if missing:
            raise ValueError(f"sustained entry lacks {sorted(missing)}")
        if str(e["device"]).startswith("cuda") and e["duration_s"] < SUSTAINED_MIN_S:
            raise ValueError(f"sustained test on {e['device']} ran {e['duration_s']:.1f} s < 60 s (SPEC 8.4)")
    return r["roofs"]


def run_roofs(root, *, exp_id: str = "p3-roofs", phase: int = 3, device: str = "auto", repeats: int = 3,
              copy_mib: int | None = None, sizes: list[int] | None = None, iters: int | None = None,
              telemetry_hz: float = 10.0, notes: str = "", sustained: bool = False,
              sustained_s: float = SUSTAINED_MIN_S, sustained_n: int = SUSTAINED_N, log=print):
    """Measure the roofs with telemetry running, and save results/<exp_id>/<run_id>/{meta,roofs}.json + gpu.csv.
    ``sustained`` (v1.7): then the sustained card test on every visible GPU, one after the other."""
    import os
    import subprocess
    import sys
    from datetime import UTC, datetime
    from pathlib import Path

    from llmserve import runner
    from llmserve.telemetry import gpu

    if repeats < 3:
        raise ValueError("SPEC 7.1: >= 3 repeats")
    if sustained and pick_device(device) == "cuda" and sustained_s < SUSTAINED_MIN_S:
        raise ValueError(f"SPEC 8.4: the sustained test needs >= {SUSTAINED_MIN_S:g} s per GPU, got {sustained_s:g}")
    root = Path(root)
    sha, dirty = runner.git_info(root)
    exp_dir = root / "results" / exp_id
    run_id = runner.new_run_id(sha, exp_dir)
    run_dir = exp_dir / run_id
    run_dir.mkdir(parents=True)
    start = datetime.now(UTC)
    tele = subprocess.Popen([sys.executable, "-m", "llmserve.telemetry.gpu", "--out", str(run_dir / "gpu.csv"),
                             "--hz", str(telemetry_hz), "--pid", str(os.getpid())], cwd=root,
                            stdout=subprocess.DEVNULL)
    try:
        time.sleep(0.5)
        t0 = time.perf_counter_ns()
        res = measure(device, copy_mib=copy_mib, sizes=sizes, repeats=repeats, iters=iters)
        t1 = time.perf_counter_ns()
        sus_raw = []
        if sustained:
            for dev_s in sustained_devices(str(res["device"])):
                log(f"sustained test on {dev_s}: {sustained_s:g} s of n={sustained_n} matmuls ...")
                sus_raw.append((dev_s, sustained_matmul(dev_s, duration_s=sustained_s, n=sustained_n)))
                time.sleep(0.3)  # let the sampler record the window's end
    finally:
        runner.stop(tele, 10)
    end = datetime.now(UTC)
    dev = gpu.device_index(str(res["device"]))
    res = {"run_id": run_id, "exp_id": exp_id, **res,
           "gpu": gpu.summarize_csv(run_dir / "gpu.csv", t0, t1, devices=[dev] if dev else None)}
    hw = runner.hardware(str(res["device"]))
    if sustained:
        rows = _read_csv(run_dir / "gpu.csv")
        uuids = hw.get("gpu_uuids") or []
        res["sustained"] = []
        for dev_s, m in sus_raw:
            idx = gpu.device_index(dev_s)
            st = sustained_stats(rows, device=idx if idx is not None else 0, t_from_ns=m["t_from_ns"],
                                 t_to_ns=m["t_to_ns"])
            uuid = uuids[int(idx)] if idx is not None and int(idx) < len(uuids) else None
            torch_uuid = _torch_uuid(dev_s)
            if uuid and torch_uuid and torch_uuid.removeprefix("GPU-") != uuid.removeprefix("GPU-"):
                raise RuntimeError(f"{dev_s}: torch sees {torch_uuid}, NVML index {idx} is {uuid}: set "
                                   "CUDA_DEVICE_ORDER=PCI_BUS_ID (run_batch.sh does)")
            res["sustained"].append({"device": dev_s, "uuid": uuid, **{k: m[k] for k in
                                     ("duration_s", "tflops", "n", "dtype", "iters")}, **st,
                                     "rule": "medians over the telemetry samples of this GPU inside the "
                                             "synchronised matmul window; reasons active in > 50 % of samples"})
            e = res["sustained"][-1]
            log(f"sustained {dev_s} ({uuid}): {e['tflops']:.2f} TFLOP/s over {e['duration_s']:.1f} s, SM clock "
                f"p50 {e['sm_clock_mhz_p50']} MHz, power p50 {e['power_w_p50']} W, temp p50 {e['temp_c_p50']} C, "
                f"throttle {e['throttle_reasons']}")
    cfg = {"exp_id": exp_id, "phase": phase, "kind": "roofs", "device": res["device"], "repeats": repeats,
           "copy_mib": res["memory"]["copy"]["size_bytes"] // 2**20, "matmul_sizes": [int(k) for k in res["matmul"]],
           "iters": res["memory"]["copy"]["iters"], "telemetry": {"enabled": True, "hz": telemetry_hz},
           "command": "llmserve roofs" + (" --sustained" if sustained else "")}
    if sustained:
        cfg["sustained"] = {"duration_s": sustained_s, "n": sustained_n, "devices": [d for d, _ in sus_raw]}
    meta = {"schema_version": 1, "run_id": run_id, "exp_id": exp_id, "repeat": 0, "git_commit": sha,
            "git_dirty": bool(dirty), "git_dirty_paths": dirty, "config_path": "llmserve roofs (CLI arguments)",
            "config": cfg, "platform": runner.detect_platform(), "hardware": hw,
            "versions": runner.versions(),
            "models": [{"id": "none", "revision": None, "role": "microbenchmark (no model)"}],
            "trace_id": "none (microbenchmark)", "seed": 0,
            "start_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end_utc": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "backend_state": {"method": "restart", "detail": "fresh `llmserve roofs` process; no serving backend"},
            "notes": notes or f"{repeats} timed repeats per roof inside this run (SPEC 7.1)"}
    runner.write_json(run_dir / "roofs.json", res)
    runner.write_json(run_dir / "meta.json", meta)
    validate_roofs_dir(run_dir)
    runner.append_index(root, {"run_id": run_id, "exp_id": exp_id, "phase": phase, "platform": meta["platform"],
                               "config": "llmserve roofs", "trace_id": meta["trace_id"], "git_commit": sha,
                               "start_utc": meta["start_utc"], "notes": meta["notes"]})
    r = res["roofs"]
    log(f"roofs on {res['device_name']}: copy {r['bandwidth_gbps']:.1f} GB/s, read {r['read_bandwidth_gbps']:.1f} "
        f"GB/s, FP16 matmul {r['fp16_tflops']:.2f} TFLOP/s (n={r['fp16_tflops_size']}) -> {run_dir.relative_to(root)}")
    return run_dir
