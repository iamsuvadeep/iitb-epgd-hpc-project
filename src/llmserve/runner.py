"""One experiment run, end to end (ARCH §1, §3.4, §4; SPEC §7).

    start server → wait for /health → start telemetry → replay the trace (open loop) → scrape /stats →
    stop telemetry and server → count tokens → summary.json, quality.json, meta.json → validate → runs_index.csv

**Processes (ARCH §4).** The backend server (``llmserve serve``) and the telemetry sampler are child processes; the
load generator runs in this process, which does nothing else while the trace replays.

**Fresh backend state (SPEC §7.1 v1.1, ADR-008).** Every run, each repeat included, starts a *new* server process,
so no KV or prefix cache survives from an earlier run. ``meta.json`` records ``backend_state.method = "restart"`` and
the server's pid (a different pid for each repeat). The server's own warm-up (in ``/health``) and the trace's warm-up
requests still happen after the restart.

**Run ID** = ``<UTC yyyymmddThhmmss>-<short git sha>`` (ARCH §3.4). ``git_dirty`` means *code or config* differ
from the commit: it ignores untracked files and everything under ``results/`` (each run appends to the tracked
``results/runs_index.csv``, which would otherwise mark every later run of a session dirty; that happened to the first
P2 fake sweep). The dirty paths themselves are recorded in ``meta.json`` (``git_dirty_paths``).
"""

from __future__ import annotations

import csv
import gzip
import importlib.metadata as md
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from llmserve import config, prompts, schema
from llmserve.analysis import metrics
from llmserve.eval import quality
from llmserve.loadgen import client
from llmserve.telemetry import gpu
from llmserve.workload import fleurs, traces

MAX_FILE_BYTES = 2 * 1024 * 1024  # ARCH 3.4: gzip requests/gpu above 2 MB; truncate server.log to the last 2 MB
INDEX_COLUMNS = ["run_id", "exp_id", "phase", "platform", "config", "trace_id", "git_commit", "start_utc", "notes"]
VERSION_LIBS = ["torch", "transformers", "tokenizers", "safetensors", "fastapi", "uvicorn", "httpx", "aiohttp", "numpy",
                "sacrebleu", "jiwer", "psutil", "nvidia-ml-py", "vllm", "llmserve"]


# --- environment facts ---------------------------------------------------------------------------------------

def git_info(root: Path) -> tuple[str, list[str]]:
    """(short sha, tracked paths outside results/ that differ from HEAD)."""
    sha = subprocess.run(["git", "rev-parse", "--short=7", "HEAD"], cwd=root, capture_output=True, text=True,
                         check=True).stdout.strip()
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results"],
                         cwd=root, capture_output=True, text=True, check=True).stdout
    return sha, [ln[3:] for ln in out.splitlines() if ln.strip()]


def detect_platform() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").exists():
        return "kaggle"
    return "mac" if sys.platform == "darwin" else "other"


def versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for lib in VERSION_LIBS:
        try:
            out[lib] = md.version(lib)
        except md.PackageNotFoundError:
            pass
    return out


def parse_gpu_query(text: str) -> list[dict]:
    """``nvidia-smi --query-gpu=index,name,driver_version,uuid --format=csv,noheader`` -> one dict per GPU."""
    out = []
    for line in text.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 4:
            out.append({"index": int(f[0]), "name": f[1], "driver": f[2], "uuid": f[3]})
    return out


def backend_gpu(gpus: list[dict], device: str | None) -> dict | None:
    """The GPU a torch device string runs on ("cuda" -> index 0); None for mps/cpu or when no GPU is listed."""
    from llmserve.telemetry import gpu as tgpu

    idx = tgpu.device_index(device)
    for g in gpus:
        if idx is not None and str(g["index"]) == idx:
            return {"index": g["index"], "uuid": g["uuid"]}
    return None


def backend_gpu_indices(cfg) -> list[int]:
    """Physical GPU indices a server config uses (P7): its ``gpus`` pin; else vLLM's first ``tensor_parallel_size``
    GPUs; else the index of its torch device ("cuda" -> 0, "cuda:1" -> 1); [] off-GPU."""
    from llmserve.telemetry import gpu as tgpu

    if getattr(cfg, "gpus", None):
        return list(cfg.gpus)
    if getattr(cfg, "name", None) == "vllm":
        return list(range(cfg.tensor_parallel_size))
    idx = tgpu.device_index(getattr(cfg, "device", None))
    return [int(idx)] if idx is not None else []


def run_gpu_indices(exp: config.Experiment) -> list[int]:
    """Every GPU the run's LLM server(s) use: all replicas' pins (O4c), else the backend's own GPUs."""
    if exp.file.replicas is not None:
        return sorted(g for pin in exp.file.replicas.gpus for g in pin)
    return backend_gpu_indices(exp.backend)


def mps_running() -> bool:
    """True iff a CUDA MPS control daemon answers (``echo get_server_list | nvidia-cuda-mps-control``)."""
    try:
        return subprocess.run(["nvidia-cuda-mps-control"], input="get_server_list\n", capture_output=True, text=True,
                              timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def child_env(gpus: list[int] | None, base: dict | None = None) -> dict:
    """Environment of a server process: CUDA ordinals in PCI bus order (= NVML indices), pinned to ``gpus``."""
    env = {**(os.environ if base is None else base), "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
           "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    if gpus:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
    return env


def backend_gpus(gpus: list[dict], indices: list[int]) -> list[dict]:
    """``meta.json → hardware.backend_gpus`` (P7): index and UUID of every GPU in ``indices``."""
    by = {g["index"]: g for g in gpus}
    return [{"index": i, "uuid": by[i]["uuid"] if i in by else None} for i in indices]


def hardware(device: str | None = None, indices: list[int] | None = None,
             asr_indices: list[int] | None = None) -> dict:
    """Run hardware metadata (SPEC 7.2). ``device``: the backend's torch device, for ``backend_gpu`` (v1.3).
    ``indices`` (P7): every GPU of the backend server(s); ``backend_gpu`` is then the first of them."""
    import psutil

    hw = {"gpu_name": None, "gpu_count": 0, "driver": None, "cuda": None, "cpu": platform.processor() or "unknown",
          "memory_gb": round(psutil.virtual_memory().total / 1024**3, 2), "gpu_uuids": None, "backend_gpu": None}
    if sys.platform == "darwin":
        brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        hw["cpu"] = brand.stdout.strip() or hw["cpu"]
        if platform.machine() == "arm64":
            hw["gpu_name"], hw["gpu_count"] = f"{hw['cpu']} GPU (MPS)", 1
    try:
        q = parse_gpu_query(subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,driver_version,uuid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True).stdout)
        if q:
            hw["gpu_name"], hw["gpu_count"], hw["driver"] = q[0]["name"], len(q), q[0]["driver"]
            hw["gpu_uuids"] = [g["uuid"] for g in q]
            hw["backend_gpu"] = backend_gpu(q, device)
            if indices:
                hw["backend_gpus"] = backend_gpus(q, indices)
                hw["backend_gpu"] = hw["backend_gpus"][0]
            if asr_indices:
                hw["asr_gpus"] = backend_gpus(q, asr_indices)
        top = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10).stdout
        if "CUDA Version:" in top:
            hw["cuda"] = top.split("CUDA Version:")[1].split()[0]
    except (FileNotFoundError, subprocess.SubprocessError, IndexError):
        pass
    # torch's own CUDA runtime differs from the driver's CUDA version (Kaggle: driver 13.0, torch cu121 = 12.1).
    # Asked in a child process so the load-generator process never imports torch.
    try:
        out = subprocess.run([sys.executable, "-c", "import torch; print(torch.version.cuda or '')"],
                             capture_output=True, text=True, timeout=120, check=True).stdout.strip()
        hw["torch_cuda"] = out or None
    except (subprocess.SubprocessError, OSError):
        hw["torch_cuda"] = None
    return hw


def new_run_id(sha: str, exp_dir: Path) -> str:
    while True:
        rid = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}-{sha}"
        if not (exp_dir / rid).exists():
            return rid
        time.sleep(1.0)


# --- child processes -----------------------------------------------------------------------------------------

def server_command(exp: config.Experiment, port: int, trace_dir: Path | None = None) -> list[str]:
    cmd = [sys.executable, "-u", "-m", "llmserve.cli", "serve", "--config", str(exp.root / exp.file.backend),
           "--port", str(port)]
    if exp.profile is not None and trace_dir is not None:
        cmd += ["--profile-dir", str(trace_dir)]
        if exp.profile.start_s is not None:  # timed window (in-process servers); vLLM is driven over HTTP
            cmd += ["--profile-start-s", str(exp.profile.start_s), "--profile-duration-s", str(exp.profile.duration_s)]
    return cmd


def start_server(exp: config.Experiment, log_path: Path, port: int, trace_dir: Path | None = None,
                 backend=None) -> subprocess.Popen:
    env = child_env((backend or exp.backend).gpus)
    log = open(log_path, "w")
    return subprocess.Popen(server_command(exp, port, trace_dir), cwd=exp.root, stdout=log, stderr=subprocess.STDOUT,
                            env=env, start_new_session=True)


def start_child(cmd: list[str], log_path: Path, cwd: Path, gpus: list[int] | None = None) -> subprocess.Popen:
    """A helper server process (P6: ASR server, gateway), own session, output to ``log_path``; ``gpus`` pins it."""
    env = child_env(gpus)
    return subprocess.Popen(cmd, cwd=cwd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)


def wait_healthy(proc: subprocess.Popen, base: str, timeout_s: float) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode} before becoming healthy")
        try:
            if httpx.get(base + "/health", timeout=2).status_code == 200:
                return time.perf_counter() - t0
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"server not healthy after {timeout_s} s")


def stop(proc: subprocess.Popen | None, timeout_s: float = 30) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def scrape(base: str, backend_name: str = "") -> dict | None:
    """The backend's own report: ``/stats`` (our servers) or, for vLLM, its Prometheus ``/metrics`` parsed."""
    try:
        if backend_name == "vllm":
            from llmserve.backends import vllm_launcher

            return vllm_launcher.parse_metrics(httpx.get(base + "/metrics", timeout=5).text)
        return httpx.get(base + "/stats", timeout=5).json()
    except (httpx.HTTPError, ValueError):
        return None


# --- files ---------------------------------------------------------------------------------------------------

def write_jsonl(path: Path, rows: list[dict]) -> Path:
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    if len(data) > MAX_FILE_BYTES:
        path = path.with_suffix(path.suffix + ".gz")
        path.write_bytes(gzip.compress(data))
    else:
        path.write_bytes(data)
    return path


def compress_if_large(path: Path) -> None:
    if path.exists() and path.stat().st_size > MAX_FILE_BYTES:
        Path(str(path) + ".gz").write_bytes(gzip.compress(path.read_bytes()))
        path.unlink()


def truncate_log(path: Path) -> None:
    if path.exists() and path.stat().st_size > MAX_FILE_BYTES:
        data = path.read_bytes()[-MAX_FILE_BYTES:]
        path.write_bytes(b"[... truncated to the last 2 MB ...]\n" + data)


def append_index(root: Path, row: dict) -> None:
    p = root / "results" / "runs_index.csv"
    new = not p.exists()
    with open(p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in INDEX_COLUMNS})


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")


# --- one run -------------------------------------------------------------------------------------------------

def run_once(exp: config.Experiment, *, repeat: int, trace_path: Path | None = None, port: int | None = None,
             early_stop_ttft_s: float | None = None, notes: str = "", health_timeout_s: float = 600,
             counter=None, log=print) -> tuple[Path, dict]:
    """Execute one run; returns (run_dir, summary)."""
    root = exp.root
    if exp.file.mps and not mps_running():  # before any run directory exists
        raise RuntimeError("mps: true needs a running CUDA MPS control daemon (bash platforms/kaggle/mps.sh start)")
    trace_path = Path(trace_path) if trace_path else root / exp.workload.trace
    header, rows = traces.load_trace(trace_path)
    # the trace names its manifest by hash (ARCH 3.2): the test manifest, or the text load pool for n > 265 (v1.6)
    manifest_file = fleurs.manifest_for_sha(root, header["manifest_sha256"],
                                            ("test",) if exp.workload.mode == "speech" else ("test", fleurs.LOAD))
    test_size = len(fleurs.load_manifest(fleurs.manifest_path(root, "test")))
    want = traces.trace_source(header["mode"], header["n_requests"], test_size)
    if want != ("test" if manifest_file == fleurs.manifest_path(root, "test") else fleurs.LOAD):
        raise ValueError(f"trace {header['trace_id']}: n={header['n_requests']} must come from {want} "
                         "(SPEC 4.1 v1.6 Scope)")
    manifest = {m["sample_id"]: m for m in fleurs.load_manifest(manifest_file)}
    lg = exp.loadgen
    b2b = lg.mode == "back_to_back"
    n_warmup = None
    b2b_info: dict = {}
    if b2b:  # SPEC 7.5 step 1: dev warm-up, then every trace row measured, in trace order, one at a time
        dev_file = fleurs.manifest_path(root, lg.warmup_split)
        dev = fleurs.load_manifest(dev_file)
        warm = traces.warmup_sample_ids(dev, {p.fleurs_id for p in exp.prompt.few_shot}, lg.warmup_n,
                                        lg.warmup_seed)
        manifest.update({m["sample_id"]: m for m in dev if m["sample_id"] in set(warm)})
        n_warmup = len(warm)
        rows = ([{"i": k, "sample_id": sid, "warmup": True} for k, sid in enumerate(warm)]
                + [{"i": n_warmup + r["i"], "sample_id": r["sample_id"], "warmup": False} for r in rows])
        b2b_info = {"warmup_sample_ids": warm, "warmup_manifest_sha256": fleurs.sha256_file(dev_file),
                    "note": "trace t_offset_s ignored: requests sent back to back (SPEC 7.5)"}
    speech = exp.workload.mode == "speech"
    if speech:  # P6: multipart audio to the gateway (ARCH 3.3); the audio files must be there (gitignored data/)
        missing = [r["sample_id"] for r in rows if not manifest[r["sample_id"]].get("audio_path")
                   or not (root / manifest[r["sample_id"]]["audio_path"]).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} audio files missing (e.g. {missing[0]}): run `llmserve "
                                    "build-workload --split test --audio` (and --split dev for back_to_back warm-up)")
        bodies = {r["sample_id"]: {"speech": {"audio_path": str(root / manifest[r["sample_id"]]["audio_path"]),
                                              "sample_id": r["sample_id"]}} for r in rows}
    else:
        bodies = {r["sample_id"]: prompts.request_body(manifest[r["sample_id"]]["en_text"], exp.prompt,
                                                       exp.model.id) for r in rows}
    count, tok_info = counter or prompts.output_token_counter(exp.model)

    sha, dirty_paths = git_info(root)
    exp_dir = root / "results" / exp.exp_id
    run_id = new_run_id(sha, exp_dir)
    run_dir = exp_dir / run_id
    run_dir.mkdir(parents=True)
    port = port or exp.backend.port
    base = f"http://{exp.backend.host}:{port}"
    start_utc = datetime.now(UTC)
    log(f"[{exp.exp_id} rep {repeat}] {run_id}: trace {header['trace_id']} ({len(rows)} requests "
        + ("back to back, service-time mode)" if b2b else f"@ {header['rate_rps']:g} req/s)"))

    if exp.file.mps:
        notes = (notes + "; " if notes else "") + "CUDA MPS on (control daemon verified before the servers started)"
    server = tele = asr_proc = gw_proc = lb_proc = None
    asr_stats = gw_stats = lb_stats = None
    replica_procs: list[subprocess.Popen] = []
    replica_stats: list = []
    is_vllm = exp.backend.name == "vllm"
    if is_vllm:  # weights load + profiling + CUDA-graph capture: minutes, not seconds
        health_timeout_s = max(health_timeout_s, 1200)
        from llmserve.backends import vllm_launcher

        # the previous run's server must have released the card before vLLM claims gpu_memory_utilization of it
        for g in run_gpu_indices(exp):
            vllm_launcher.wait_gpu_idle(g)
    try:
        trace_dir = None
        if exp.profile is not None:  # project rule: clear the trace directory before each profiled run
            trace_dir = run_dir / "traces"
            shutil.rmtree(trace_dir, ignore_errors=True)
            trace_dir.mkdir()
        reps = exp.file.replicas
        if reps is None:
            server = start_server(exp, run_dir / "server.log", port, trace_dir)
            load_s = wait_healthy(server, base, health_timeout_s)
            log(f"  server pid {server.pid} healthy after {load_s:.1f} s")
            url = base + "/v1/chat/completions"
        else:  # P7 O4(c): one server per replica, each pinned to its GPU(s), then our balancer in front
            if exp.backend.gpus is not None:
                raise ValueError("with replicas, each replica's GPUs come from replicas.gpus: no backend.gpus")
            ups = []
            for k, pin in enumerate(reps.gpus):
                pk = reps.port_of(k, port)
                p = start_server(exp, run_dir / ("server.log" if k == 0 else f"server-{k}.log"), pk, trace_dir,
                                 backend=exp.backend.model_copy(update={"gpus": pin}))
                replica_procs.append(p)
                ups.append(f"http://{exp.backend.host}:{pk}")
            server = replica_procs[0]
            base = ups[0]
            load_s = max(wait_healthy(p, u, health_timeout_s) for p, u in zip(replica_procs, ups, strict=True))
            lb_base = f"http://{reps.balancer_host}:{reps.balancer_port}"
            lb_proc = start_child([sys.executable, "-u", "-m", "llmserve.cli", "balancer", "--upstreams", *ups,
                                   "--policy", reps.policy, "--host", reps.balancer_host,
                                   "--port", str(reps.balancer_port)], run_dir / "balancer.log", root)
            wait_healthy(lb_proc, lb_base, 120)
            log(f"  {reps.count} replicas on GPUs {reps.gpus} healthy after {load_s:.1f} s; balancer "
                f"({reps.policy}) pid {lb_proc.pid}")
            url = lb_base + "/v1/chat/completions"
        if speech:  # P6: the LLM first (vLLM sizes its KV cache on an empty card), then ASR, then the gateway
            asr_base = f"http://{exp.asr.host}:{exp.asr.port}"
            asr_cmd = [sys.executable, "-u", "-m", "llmserve.cli", "asr-serve", "--config",
                       str(root / exp.file.speech.asr)]
            if exp.profile is not None and trace_dir is not None:
                (trace_dir / "asr").mkdir(exist_ok=True)
                asr_cmd += ["--profile-dir", str(trace_dir / "asr"), "--profile-remote"]  # P7: runner-aligned
            asr_proc = start_child(asr_cmd, run_dir / "asr.log", root, gpus=exp.asr.gpus)
            t_a = wait_healthy(asr_proc, asr_base, max(health_timeout_s, 900))
            gw = exp.file.speech
            gw_base = f"http://{gw.gateway_host}:{gw.gateway_port}"
            gw_proc = start_child([sys.executable, "-u", "-m", "llmserve.cli", "gateway", "--config", str(exp.path),
                                   "--llm-port", str(port)], run_dir / "gateway.log", root)
            t_g = wait_healthy(gw_proc, gw_base, 120)
            log(f"  ASR pid {asr_proc.pid} healthy after {t_a:.1f} s; gateway pid {gw_proc.pid} after {t_g:.1f} s")
            url = gw_base + "/v1/speech-translate"
        if exp.telemetry.enabled:
            tele = subprocess.Popen([sys.executable, "-m", "llmserve.telemetry.gpu", "--out", str(run_dir / "gpu.csv"),
                                     "--hz", str(exp.telemetry.hz), "--pid", str(server.pid),
                                     *([] if is_vllm else ["--stats-url", base + "/stats"])],
                                    cwd=root, stdout=subprocess.DEVNULL)
            time.sleep(0.5)  # a few samples before the first request
        stats_before = scrape(base, exp.backend.name)
        prof_thread = prof_res = None
        prof_targets = {**({"llm": base} if is_vllm else {}), **({"asr": asr_base} if speech else {})}
        bracket = exp.profile is not None and exp.profile.bracket_load
        if bracket:  # P7: open while the engine is idle (before any request), close after the last response
            if not is_vllm:
                raise ValueError("profile.bracket_load drives vLLM's profiler endpoints: vllm backends only")
            prof_res = {"mode": "bracket_load", "base": base, "error": None}
            try:
                prof_res["start_sent_unix"] = time.time()
                httpx.post(base + "/start_profile", timeout=120).raise_for_status()
                prof_res["start_ack_unix"], prof_res["start_ack_perf_ns"] = time.time(), time.perf_counter_ns()
            except httpx.HTTPError as e:
                prof_res["error"] = f"start: {type(e).__name__}: {e}"[:300]
        elif exp.profile is not None and prof_targets:
            # P7: vLLM (no in-process window) and the ASR server are driven over HTTP, and every window opens at ONE
            # wall-clock instant, load start + start_s (P6 handover: the two windows barely overlapped)
            from llmserve.profiling import aligned

            prof_thread, prof_res = aligned.start_thread(prof_targets, start_s=exp.profile.start_s,
                                                         duration_s=exp.profile.duration_s)
        diag: dict = {}
        if b2b:
            records = client.run_back_to_back(url, rows, bodies, timeout_s=lg.request_timeout_s, diag=diag)
        elif lg.client == "httpx":  # P6-AC0(b): the P2-P4 client, restored verbatim (single process)
            from llmserve.loadgen import client_httpx

            records = client_httpx.run(base + "/v1/chat/completions", rows, bodies, n_total=len(rows),
                                       timeout_s=lg.request_timeout_s,
                                       early_stop_ttft_s=early_stop_ttft_s or lg.early_stop_ttft_s, diag=diag)
        else:
            records = client.run(url, rows, bodies, n_total=len(rows),
                                 timeout_s=lg.request_timeout_s, workers=lg.workers,
                                 early_stop_ttft_s=early_stop_ttft_s or lg.early_stop_ttft_s, diag=diag)
        if bracket:
            try:
                prof_res["stop_sent_unix"], prof_res["stop_sent_perf_ns"] = time.time(), time.perf_counter_ns()
                httpx.post(base + "/stop_profile", timeout=900).raise_for_status()
                prof_res["stop_ack_unix"] = time.time()
            except httpx.HTTPError as e:
                prof_res["error"] = (prof_res["error"] + "; " if prof_res["error"] else "") + \
                    f"stop: {type(e).__name__}: {e}"[:300]
            else:  # p7d: vLLM acknowledges at once and its workers export afterwards (one file per TP rank)
                from llmserve.profiling import trace_analysis

                n_ranks = exp.backend.tensor_parallel_size
                log(f"  waiting for the trace export ({n_ranks} rank file(s)) before stopping the server ...")
                ex = trace_analysis.wait_for_trace_export(
                    trace_dir, n_expected=n_ranks, settle_s=float(os.environ.get("LLMSERVE_TRACE_SETTLE_S", "15")),
                    timeout_s=1200)
                prof_res["export"] = {"n_expected": n_ranks, **ex}
                if ex["error"]:
                    prof_res["error"] = (prof_res["error"] + "; " if prof_res["error"] else "") + ex["error"]
                log(f"  trace export: {len(ex['files'])} file(s), {sum(ex['sizes'].values()) / 1e6:.1f} MB, "
                    f"{ex['wait_s']:.0f} s")
            prof_res["rule"] = ("bracket_load: /start_profile before the first request, /stop_profile after the last "
                                "response; the engine is idle at both edges (P7: TP=2 deadlocked mid-step)")
            write_json(run_dir / "profile_window.json", prof_res)
            log(f"  profiler window bracketing the load: error {prof_res['error']}")
        if prof_thread is not None:
            prof_thread.join(timeout=600)
            write_json(run_dir / "profile_window.json", prof_res)
            log(f"  aligned profiler window ({', '.join(prof_targets)}): overlap {prof_res.get('overlap_s')} s")
        stats_after = scrape(base, exp.backend.name)
        if lb_proc is not None:
            lb_stats = scrape(lb_base)
            replica_stats = [scrape(f"http://{exp.backend.host}:{exp.file.replicas.port_of(k, port)}",
                                    exp.backend.name) for k in range(exp.file.replicas.count)]
        if speech:
            asr_stats, gw_stats = scrape(asr_base), scrape(gw_base)
    finally:
        stop(gw_proc, 10)
        stop(lb_proc, 10)
        stop(asr_proc)
        stop(tele, 10)
        for p in replica_procs or [server]:
            stop(p)
    end_utc = datetime.now(UTC)

    records, early = client.finalize(records, count)
    if exp.profile is not None:
        from llmserve.profiling import trace_analysis

        tr = trace_analysis.analyze_run_traces(run_dir)
        log(f"  profile: {tr['trace_files'] if tr else 'NO TRACE WRITTEN'}; HTA {tr['hta'] if tr else '-'}")
        notes = (notes + "; " if notes else "") + ("profiled run (torch.profiler window): latency inside the window "
                                                  "includes profiler overhead; not a latency point")
        if (run_dir / "profile_window.json").exists():
            notes += "; profiler windows aligned across processes (profile_window.json)"
    write_jsonl(run_dir / "requests.jsonl", records)

    slo = metrics.SLOS[exp.slo]
    summary = metrics.summarize(records, n_total=len(rows), slo=slo, run_id=run_id, exp_id=exp.exp_id,
                                n_warmup=n_warmup, max_new_tokens=exp.prompt.max_new_tokens)
    summary["early_stopped"] = early
    if early:  # SPEC 7.3: saturated runs stopped early are failing (v1.4: per tier, see metrics.apply_early_stop)
        metrics.apply_early_stop(summary, early_stop_ttft_s or lg.early_stop_ttft_s)
    measured = [r for r in records if not r["warmup"] and r["t_send_ns"] is not None]
    t_from = min((r["t_send_ns"] for r in measured), default=None)
    t_to = max((r["t_last_ns"] for r in measured if r["t_last_ns"]), default=None)
    idx = run_gpu_indices(exp)
    summary["gpu"] = (gpu.summarize_csv(run_dir / "gpu.csv", t_from, t_to,
                                        devices=[str(i) for i in idx] if idx else None)
                      if exp.telemetry.enabled else None)
    if exp.telemetry.enabled and (len(idx) > 1 or (speech and exp.asr.gpus)):  # P7: each GPU on its own as well
        devs = sorted(set(idx) | set((exp.asr.gpus or []) if speech else []))
        summary["gpu"]["per_device"] = {str(i): gpu.summarize_csv(run_dir / "gpu.csv", t_from, t_to, devices=[str(i)])
                                        for i in devs}
    summary["backend"] = {"before": stats_before, "after": stats_after} if stats_after is not None else None
    if speech:  # P6: the ASR server's and the gateway's own reports (batch sizes, busy time, in-flight peak)
        summary["backend"] = {**(summary["backend"] or {}), "asr": asr_stats, "gateway": gw_stats}
    if lb_stats is not None:  # P7 O4(c): how the balancer spread the load; each replica's own /stats or /metrics
        summary["backend"] = {**(summary["backend"] or {}), "replicas": lb_stats, "replica_after": replica_stats}
    server_versions = None
    if is_vllm:  # P5-AC1: KV capacity, settings and served decoding, from /metrics + the server log + the config
        from llmserve.backends import vllm_launcher

        log_info = vllm_launcher.parse_server_log((run_dir / "server.log").read_text(errors="replace"))
        facts = vllm_launcher.server_facts(exp.backend, stats_after, log_info)
        summary["backend"] = {**(summary["backend"] or {}), "server_facts": facts, "server_log": log_info}
        if exp.file.replicas is not None and exp.file.replicas.count > 1:
            summary["backend"]["replica_logs"] = [
                vllm_launcher.parse_server_log((run_dir / f"server-{k}.log").read_text(errors="replace"))
                for k in range(1, exp.file.replicas.count)]
        py = Path(exp.backend.python)
        server_versions = vllm_launcher.stack_versions(py if py.is_absolute() else root / py) or None
    summary["client"] = diag
    write_json(run_dir / "summary.json", summary)

    write_json(run_dir / "quality.json", quality.score_run(records, manifest, mode=exp.workload.mode))

    resolved = exp.resolved()
    resolved["workload"]["trace"] = str(trace_path.relative_to(root)) if trace_path.is_relative_to(root) else str(
        trace_path)
    resolved["port"] = port
    resolved["loadgen"]["early_stop_ttft_s"] = early_stop_ttft_s or exp.loadgen.early_stop_ttft_s  # effective value
    resolved["loadgen"].update(b2b_info)
    model_refs = [{"id": exp.model.id, "revision": exp.model.revision, "role": exp.model.role}]
    if exp.asr_model is not None:
        model_refs.append({"id": exp.asr_model.id, "revision": exp.asr_model.revision, "role": exp.asr_model.role})
    if tok_info.get("repo") and tok_info["repo"] != exp.model.id:
        model_refs.append({"id": tok_info["repo"], "revision": tok_info.get("commit"), "role": "tokenizer"})
    meta = {
        "schema_version": 1, "run_id": run_id, "exp_id": exp.exp_id, "repeat": repeat,
        "git_commit": sha, "git_dirty": bool(dirty_paths), "git_dirty_paths": dirty_paths,
        "config_path": resolved["config_path"], "config": resolved,
        "platform": detect_platform(), "hardware": hardware(getattr(exp.backend, "device", None), run_gpu_indices(exp),
                                                   (backend_gpu_indices(exp.asr) if speech else None)),
        "versions": versions(), "server_versions": server_versions, "models": model_refs,
        "trace_id": header["trace_id"], "seed": header["seed"],
        "start_utc": start_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "end_utc": end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "backend_state": {"method": "restart", "server_pid": server.pid,
                          "detail": "new `llmserve serve` process for this run (no cache carried over); server "
                                    f"healthy {load_s:.1f} s after start"},
        "offered_rps": None if b2b else header["rate_rps"],  # back_to_back has no arrival rate
        "tokenizer": tok_info,
        "notes": notes,
    }
    write_json(run_dir / "meta.json", meta)
    compress_if_large(run_dir / "gpu.csv")
    for name in ("server.log", "asr.log", "gateway.log", "balancer.log",
                 *(f"server-{k}.log" for k in range(1, exp.file.replicas.count if exp.file.replicas else 1))):
        truncate_log(run_dir / name)
    schema.validate_run_dir(run_dir)
    append_index(root, {"run_id": run_id, "exp_id": exp.exp_id, "phase": exp.phase, "platform": meta["platform"],
                        "config": resolved["config_path"], "trace_id": header["trace_id"], "git_commit": sha,
                        "start_utc": meta["start_utc"], "notes": notes})
    s = summary
    lat = s["latency"]
    log(f"  done: ok {s['n_ok']}/{s['n_measured']} measured, P95 TTFT {lat['ttft_s']['p95']}, "
        f"P95 TPOT {lat['tpot_s']['p95']}, send-lag P99 {s['send_lag_ms']['p99']:.2f} ms, "
        f"SLO {'PASS' if s['slo']['meets'] else 'FAIL'}{' (early stop)' if early else ''}"
        + (f", relaxed {'PASS' if s['slo_relaxed']['meets'] else 'FAIL'}" if s.get("slo_relaxed") else ""))
    return run_dir, summary


def existing_runs(exp: config.Experiment, trace_id: str) -> list[tuple[Path, bool]]:
    """(run_dir, send_lag_valid) of this experiment's earlier runs on the same trace."""
    out = []
    exp_dir = exp.root / "results" / exp.exp_id
    if exp_dir.is_dir():
        for rd in sorted(exp_dir.iterdir()):
            if (rd / "meta.json").exists() and (rd / "summary.json").exists():
                if json.loads((rd / "meta.json").read_text())["trace_id"] == trace_id:
                    out.append((rd, json.loads((rd / "summary.json").read_text())["send_lag_ms"]["valid"]))
    return out


def run_experiment(exp: config.Experiment, *, port: int | None = None, top_up: bool = False,
                   max_invalid_retries: int = 2, log=print) -> list[Path]:
    """Run until the experiment has ``repeats`` runs with valid send lag (SPEC 7.1: >= 3 repeats; a run whose P99
    send lag exceeds 10 ms is invalid and is re-run). Invalid runs are kept, never deleted.

    ``top_up``: count this experiment's earlier valid runs on the same trace, and only add the missing ones.
    """
    counter = prompts.output_token_counter(exp.model)
    header, _ = traces.load_trace(exp.root / exp.workload.trace)
    earlier = existing_runs(exp, header["trace_id"]) if top_up else []
    valid = sum(1 for _, ok in earlier if ok)
    invalid_ids = [rd.name for rd, ok in earlier if not ok]
    rep = len(earlier)
    budget = exp.repeats - valid + max_invalid_retries
    dirs = []
    while valid < exp.repeats and budget > 0:
        note = f"repeat {rep + 1}"
        if invalid_ids:
            note += f"; re-run for invalid send lag in {', '.join(invalid_ids)} (SPEC 7.1)"
        d, s = run_once(exp, repeat=rep, port=port, counter=counter, log=log, notes=note)
        dirs.append(d)
        rep += 1
        budget -= 1
        if s["send_lag_ms"]["valid"]:
            valid += 1
        else:
            invalid_ids.append(d.name)
            log(f"  send lag invalid (P99 {s['send_lag_ms']['p99']:.2f} ms > 10 ms): run kept, another repeat follows")
    if valid < exp.repeats:
        log(f"WARNING: only {valid} valid repeats after the retry budget; invalid: {invalid_ids}")
    return dirs


def run_sweep(exp: config.Experiment, *, port: int | None = None, log=print) -> Path:
    """Capacity search (SPEC 7.3). Traces are generated per probe rate with the sweep's seed (same requests in the
    same order at every rate); results/<exp_id>/sweep.json records every probe and the bracket."""
    from llmserve.analysis import capacity

    sw = exp.sweep
    if sw is None:
        raise ValueError(f"{exp.path}: no `sweep:` section")
    root = exp.root
    manifests: dict[str, tuple[list[dict], str]] = {}

    def manifest(source: str) -> tuple[list[dict], str]:
        if source not in manifests:
            mfile = fleurs.manifest_path(root, source)
            manifests[source] = (fleurs.load_manifest(mfile), fleurs.sha256_file(mfile))
        return manifests[source]

    test_size = len(manifest("test")[0])
    counter = prompts.output_token_counter(exp.model)
    cache: dict[float, list[dict]] = {}  # rate -> summaries of this sweep's runs (shared by both tiers' searches)
    tier_now = {"tier": sw.tier}

    def probe(rate: float, rep: int) -> dict:
        n = sw.trace_length(rate)  # v1.6: the 60 s window (SPEC 7.1), or the fixed n of earlier phases
        rows, msha = manifest(traces.trace_source(exp.workload.mode, n, test_size))
        header, body = traces.make_trace(rows, msha, exp.workload.mode, rate, n, sw.seed)
        tpath = traces.write_trace(root / "results" / "traces", header, body)
        slo_ = metrics.tier_slo(exp.slo, tier_now["tier"])  # early stop at the searched tier's bound (SPEC 7.3)
        _, s = run_once(exp, repeat=rep, trace_path=tpath, port=port, counter=counter, log=log,
                        early_stop_ttft_s=sw.early_stop_ttft_factor * slo_.ttft_p95_max_s,
                        notes=f"sweep ({tier_now['tier']}) rate {rate:g} req/s repeat {rep + 1}"
                              + (f", n {n} (window {sw.window_s:g} s)" if sw.window_s else ""))
        return s

    def search(tier: str, bracket) -> dict:
        tier_now["tier"] = tier
        slo = metrics.tier_slo(exp.slo, tier)  # v1.4: the tier this search judges (SPEC 7.3 Tiers)
        key = metrics.TIER_KEYS[tier]
        return capacity.capacity_search(capacity.cached_probe(probe, cache, tier_key=key), start_rps=sw.start_rps,
                                        slo=slo, rel_tol=sw.rel_tol, max_bisect=sw.max_bisect_steps,
                                        repeats=exp.repeats, tier_key=key, initial_bracket=bracket,
                                        max_rps=max_rps, log=log)

    max_rps = sw.max_rps
    if exp.workload.mode == "speech" and sw.window_s:  # SPEC 4.1: speech traces have n <= test size
        lim = traces.max_window_rate(test_size, sw.window_s, sw.min_measured)
        max_rps = lim if max_rps is None else min(max_rps, lim)

    def write(name: str, res: dict, t0) -> Path:
        out = {"exp_id": exp.exp_id, "config_path": exp.resolved()["config_path"], "started_utc": t0.isoformat(),
               "finished_utc": datetime.now(UTC).isoformat(), "sweep": sw.model_dump(mode="json"), **res}
        p = root / "results" / exp.exp_id / name
        p.parent.mkdir(parents=True, exist_ok=True)
        write_json(p, out)
        log(f"capacity ({res['tier']}): {res['capacity_rps']} req/s = {res['capacity_users']} users, "
            f"bracket {res['bracket_rps']} req/s" + (f"; re-check: {res['recheck']['outcome']}"
                                                     if res.get("recheck") else ""))
        return p

    t0 = datetime.now(UTC)
    res = search(sw.tier, sw.bracket_rps)
    p = write("sweep.json", res, t0)
    if sw.also_relaxed:
        t1 = datetime.now(UTC)
        b = res["bracket_rps"]
        rel = search("relaxed", tuple(b) if None not in b else sw.bracket_rps)
        rel["shared_runs_with"] = "sweep.json"
        write(RELAXED_SWEEP_FILE, rel, t1)
    return p


RELAXED_SWEEP_FILE = "sweep-relaxed.json"


def run_censored_strict(exp: config.Experiment, *, port: int | None = None, log=print) -> Path:
    """SPEC 7.3 v1.4 censored strict test (request-level batchers): the experiment's repeats (>= 3 valid) on
    ``text-r0.05-n70-s1``, then results/<exp_id>/sweep.json with ``tier: strict`` and the censored verdict
    (``capacity.censored_strict_result``). Earlier valid runs on the same trace are counted (top-up)."""
    from llmserve.analysis import capacity

    if not exp.censored_strict:
        raise ValueError(f"{exp.path}: not a censored_strict experiment")
    t0 = datetime.now(UTC)
    run_experiment(exp, port=port, top_up=True, log=log)
    header, _ = traces.load_trace(exp.root / exp.workload.trace)
    summaries = []
    for rd, valid in existing_runs(exp, header["trace_id"]):
        if valid:
            summaries.append(json.loads((rd / "summary.json").read_text()))
    res = capacity.censored_strict_result(summaries, rate_rps=header["rate_rps"])
    out = {"exp_id": exp.exp_id, "config_path": exp.resolved()["config_path"], "started_utc": t0.isoformat(),
           "finished_utc": datetime.now(UTC).isoformat(), "trace_id": header["trace_id"], **res}
    p = exp.root / "results" / exp.exp_id / "sweep.json"
    write_json(p, out)
    log(f"censored strict test: median P95 TTFT {res['median_ttft_p95_s']} s over {len(summaries)} runs -> "
        f"{res['label']}")
    return p
