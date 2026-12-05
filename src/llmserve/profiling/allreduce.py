"""All-reduce microbenchmark and GPU topology (P7-AC1, SPEC 8.6): what one tensor-parallel all-reduce costs on the
session's two T4s.

**Why it matters (H6).** Tensor parallelism (TP=2) splits every weight matrix across the two GPUs. After the
attention output projection and after the MLP down projection of every layer, each GPU holds a partial sum of the
layer's output, and the two halves must be added: an **all-reduce**. Llama-3.1-8B has 32 layers, so that is 64
all-reduces per decode step, each of ``batch x hidden x 2 B`` = B x 8 KiB (hidden 4096, FP16). At batch 1 every
all-reduce is tiny, so its cost is the fixed **latency** of a transfer over PCIe (and through host memory if the
GPUs cannot talk directly: no P2P), not bandwidth. This benchmark measures that cost for 8 KiB to 64 MiB.

**Method.** ``world`` processes (one per GPU), ``torch.distributed`` with NCCL (gloo on CPU for tests). Per size:
``warmup`` all-reduces, then ``repeats`` timed blocks of ``iters`` all-reduces. Each block starts after a barrier and
a device synchronise and ends with a synchronise; each rank times its own block, and the block's time is the slowest
rank's (an all-reduce is done only when every rank has it). The result is checked: every rank contributes
``rank + 1``, so each element must equal n(n+1)/2.

**Bandwidth** (nccl-tests convention): algbw = bytes / time; busbw = algbw x 2(n-1)/n, the bytes each link carries
in a ring all-reduce, comparable with the link bandwidth.

**Topology** (SPEC 8.6): ``nvidia-smi topo -m`` (how the GPUs connect: PIX/PXB/PHB/NODE/SYS), ``nvidia-smi topo -p2p
r`` (peer-to-peer read support), ``torch.cuda.can_device_access_peer``, and the transports NCCL chose (``NCCL_DEBUG=
INFO`` lines "via P2P/..." or "via SHM/...").
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import time
from pathlib import Path

KIB, MIB = 1024, 2**20


def size_grid(lo: int = 8 * KIB, hi: int = 64 * MIB) -> list[int]:
    out, s = [], lo
    while s <= hi:
        out.append(s)
        s *= 2
    return out


def bandwidths(*, size_bytes: int, seconds: float, world: int) -> dict:
    alg = size_bytes / seconds / 1e9
    return {"algbw_gbps": alg, "busbw_gbps": alg * 2 * (world - 1) / world}


def parse_nccl_log(text: str) -> dict:
    trans = sorted(set(re.findall(r"NCCL INFO Channel \d+(?:/\d+)? : \d+\[\d+\] -> \d+\[\d+\] via (\S+)", text)))
    chans = set(re.findall(r"NCCL INFO Channel (\d+) : \d+\[", text))
    m = re.search(r"NCCL version (\S+)", text)
    return {"transports": trans, "n_channels": len(chans), "nccl_version": m.group(1) if m else None,
            "p2p_disabled_lines": [ln.strip()[:200] for ln in text.splitlines() if "P2P is disabled" in ln][:5]}


def _stats(xs: list[float]) -> dict:
    return {"repeats": xs, "median": statistics.median(xs), "min": min(xs), "max": max(xs)}


def timing_device(backend: str, dev):
    """Where the per-rank timings are all-reduced: the benchmark's own device for NCCL (CUDA tensors only), the CPU
    for gloo."""
    import torch

    return dev if backend == "nccl" else torch.device("cpu")


def _wait_result(q, procs, timeout_s: float = 1800.0, poll_s: float = 1.0):
    """Rank 0's result, or a RuntimeError as soon as any rank has exited without one (p7b: both ranks died and the
    parent sat on the queue's timeout for 30 GPU-minutes)."""
    import queue

    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            return q.get(timeout=poll_s)
        except queue.Empty:
            dead = [(r, p.exitcode) for r, p in enumerate(procs) if p.exitcode not in (None, 0)]
            if dead:
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                raise RuntimeError(f"all-reduce rank(s) exited early (rank, exit code): {dead}") from None
    for p in procs:
        if p.is_alive():
            p.terminate()
    raise RuntimeError(f"all-reduce ranks gave no result within {timeout_s:.0f} s")


def _worker(rank: int, world: int, backend: str, port: int, sizes: list[int], iters: int, repeats: int,
            warmup: int, q) -> None:
    import torch
    import torch.distributed as dist

    dist.init_process_group(backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    cuda = backend == "nccl"
    dev = torch.device(f"cuda:{rank}") if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(dev)
    dtype = torch.float16 if cuda else torch.float32

    def sync():
        if cuda:
            torch.cuda.synchronize(dev)

    out = []
    for size in sizes:
        n = size // torch.tensor([], dtype=dtype).element_size()
        x = torch.full((n,), float(rank + 1), dtype=dtype, device=dev)
        for _ in range(warmup):
            dist.all_reduce(x)
        x.fill_(float(rank + 1))
        dist.all_reduce(x)
        sync()
        correct = bool(torch.all(x == world * (world + 1) / 2).item())
        times = []
        for _ in range(repeats):
            dist.barrier()
            sync()
            t0 = time.perf_counter()
            for _ in range(iters):
                dist.all_reduce(x)
            sync()
            times.append((time.perf_counter() - t0) / iters)
        # a block ends when the slowest rank ends; NCCL reduces device tensors only (p7b failed on a CPU tensor)
        t = torch.tensor(times, dtype=torch.float64, device=timing_device(backend, dev))
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        out.append({"size_bytes": size, "times": t.tolist(), "correct": correct})
    if rank == 0:
        q.put(out)
    dist.barrier()
    dist.destroy_process_group()


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_benchmark(*, world: int = 2, backend: str = "nccl", sizes: list[int] | None = None, iters: int = 20,
                  repeats: int = 3, warmup: int = 5, nccl_log: Path | None = None) -> dict:
    """Spawn ``world`` ranks and return the per-size timings (rank 0's view of the slowest rank)."""
    import multiprocessing as mp

    sizes = sizes or size_grid()
    if repeats < 3:
        raise ValueError("SPEC 7.1: >= 3 repeats")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    env_old = {k: os.environ.get(k) for k in ("NCCL_DEBUG", "NCCL_DEBUG_FILE")}
    if backend == "nccl" and nccl_log is not None:  # the transports NCCL picks (P2P or SHM through host memory)
        os.environ["NCCL_DEBUG"] = "INFO"
        os.environ["NCCL_DEBUG_FILE"] = str(nccl_log) + ".%p"
    try:
        procs = [ctx.Process(target=_worker, args=(r, world, backend, port, sizes, iters, repeats, warmup, q))
                 for r in range(world)]
        for p in procs:
            p.start()
        res = _wait_result(q, procs)
        for p in procs:
            p.join(timeout=120)
        bad = [p.exitcode for p in procs if p.exitcode != 0]
        if bad:
            raise RuntimeError(f"all-reduce rank(s) exited with {bad}")
    finally:
        for k, v in env_old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    rows = []
    for r in res:
        bw = [bandwidths(size_bytes=r["size_bytes"], seconds=t, world=world) for t in r["times"]]
        rows.append({"size_bytes": r["size_bytes"], "iters": iters, "s_per_op": _stats(r["times"]),
                     "us_per_op_median": 1e6 * statistics.median(r["times"]),
                     "algbw_gbps": _stats([b["algbw_gbps"] for b in bw]),
                     "busbw_gbps": _stats([b["busbw_gbps"] for b in bw]), "correct": r["correct"]})
    return {"world": world, "backend": backend, "warmup": warmup, "repeats": repeats, "sizes": rows,
            "rule": "per size: repeats x (barrier, sync, iters all-reduces, sync) timed on every rank; a block's "
                    "time is the slowest rank's; algbw = bytes/time, busbw = algbw x 2(n-1)/n (nccl-tests)"}


def topology() -> dict:
    """``nvidia-smi topo -m`` / ``topo -p2p r`` text and torch's peer-access matrix (empty off-GPU)."""
    out: dict = {"topo_m": None, "topo_p2p_r": None, "p2p": None, "nccl_version": None}
    for key, args in (("topo_m", ["nvidia-smi", "topo", "-m"]), ("topo_p2p_r", ["nvidia-smi", "topo", "-p2p", "r"])):
        try:
            out[key] = subprocess.run(args, capture_output=True, text=True, timeout=30, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        import torch

        n = torch.cuda.device_count()
        out["p2p"] = [[bool(i == j or torch.cuda.can_device_access_peer(i, j)) for j in range(n)] for i in range(n)]
        if n:
            v = torch.cuda.nccl.version()
            out["nccl_version"] = ".".join(map(str, v)) if isinstance(v, tuple) else str(v)
    except Exception:
        out["p2p"] = out["p2p"] or []
    return out


def validate_allreduce_dir(run_dir) -> dict:
    from llmserve import schema

    p = Path(run_dir)
    meta = schema.validate_meta(json.loads((p / "meta.json").read_text()))
    r = json.loads((p / "allreduce.json").read_text())
    if r["run_id"] != meta.run_id:
        raise ValueError("allreduce.json run_id differs from meta.json")
    if not r["sizes"] or any(len(s["s_per_op"]["repeats"]) < 3 or not s["correct"] for s in r["sizes"]):
        raise ValueError("every size needs >= 3 repeats and a correct result")
    return r


def run_allreduce(root, *, exp_id: str = "p7-allreduce", phase: int = 7, backend: str = "nccl",
                  sizes: list[int] | None = None, iters: int = 20, repeats: int = 3, world: int | None = None,
                  telemetry_hz: float = 10.0, notes: str = "", log=print) -> Path:
    """Topology + benchmark with telemetry; saves results/<exp_id>/<run_id>/{meta,allreduce}.json, topo.txt, gpu.csv
    and the NCCL INFO log."""
    import sys
    from datetime import UTC, datetime

    from llmserve import runner

    root = Path(root)
    if world is None:
        if backend == "nccl":
            import torch

            world = torch.cuda.device_count()
        else:
            world = 2
    if world < 2:
        raise ValueError(f"an all-reduce needs >= 2 ranks; {world} visible GPU(s)")
    sha, dirty = runner.git_info(root)
    exp_dir = root / "results" / exp_id
    run_id = runner.new_run_id(sha, exp_dir)
    run_dir = exp_dir / run_id
    run_dir.mkdir(parents=True)
    start = datetime.now(UTC)
    topo = topology()
    (run_dir / "topo.txt").write_text(f"== nvidia-smi topo -m\n{topo['topo_m']}\n== nvidia-smi topo -p2p r\n"
                                      f"{topo['topo_p2p_r']}\n== torch can_device_access_peer\n{topo['p2p']}\n")
    tele = subprocess.Popen([sys.executable, "-m", "llmserve.telemetry.gpu", "--out", str(run_dir / "gpu.csv"),
                             "--hz", str(telemetry_hz), "--pid", str(os.getpid())], cwd=root,
                            stdout=subprocess.DEVNULL)
    nlog = run_dir / "nccl.log"
    try:
        time.sleep(0.5)
        res = run_benchmark(world=world, backend=backend, sizes=sizes, iters=iters, repeats=repeats,
                            nccl_log=nlog if backend == "nccl" else None)
    finally:
        runner.stop(tele, 10)
    parts = sorted(run_dir.glob("nccl.log.*"))  # one file per rank (NCCL_DEBUG_FILE=...%p)
    if parts:
        nlog.write_text("".join(f"== {p.name}\n{p.read_text(errors='replace')}" for p in parts))
        for p in parts:
            p.unlink()
        runner.truncate_log(nlog)
    end = datetime.now(UTC)
    nccl = parse_nccl_log(nlog.read_text(errors="replace")) if nlog.exists() else None
    out = {"run_id": run_id, "exp_id": exp_id, **res, "topology": topo, "nccl": nccl}
    cfg = {"exp_id": exp_id, "phase": phase, "kind": "allreduce", "backend": backend, "world": world,
           "sizes": [s["size_bytes"] for s in res["sizes"]], "iters": iters, "repeats": repeats,
           "telemetry": {"enabled": True, "hz": telemetry_hz}, "command": "llmserve allreduce"}
    meta = {"schema_version": 1, "run_id": run_id, "exp_id": exp_id, "repeat": 0, "git_commit": sha,
            "git_dirty": bool(dirty), "git_dirty_paths": dirty, "config_path": "llmserve allreduce (CLI arguments)",
            "config": cfg, "platform": runner.detect_platform(),
            "hardware": runner.hardware("cuda" if backend == "nccl" else "cpu", list(range(world))
                                        if backend == "nccl" else None),
            "versions": runner.versions(),
            "models": [{"id": "none", "revision": None, "role": "microbenchmark (no model)"}],
            "trace_id": "none (microbenchmark)", "seed": 0,
            "start_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end_utc": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "backend_state": {"method": "restart",
                              "detail": "fresh `llmserve allreduce` processes; no serving backend"},
            "notes": notes or f"{repeats} timed blocks of {iters} all-reduces per size (SPEC 7.1)"}
    runner.write_json(run_dir / "allreduce.json", out)
    runner.write_json(run_dir / "meta.json", meta)
    validate_allreduce_dir(run_dir)
    runner.append_index(root, {"run_id": run_id, "exp_id": exp_id, "phase": phase, "platform": meta["platform"],
                               "config": "llmserve allreduce", "trace_id": meta["trace_id"], "git_commit": sha,
                               "start_utc": meta["start_utc"], "notes": meta["notes"]})
    s0, s1 = res["sizes"][0], res["sizes"][-1]
    log(f"all-reduce ({backend}, {world} ranks): {s0['size_bytes'] // KIB} KiB {s0['us_per_op_median']:.1f} us; "
        f"{s1['size_bytes'] // KIB} KiB busbw {s1['busbw_gbps']['median']:.2f} GB/s; transports "
        f"{(nccl or {}).get('transports')}; P2P {topo['p2p']} -> {run_dir.relative_to(root)}")
    return run_dir
