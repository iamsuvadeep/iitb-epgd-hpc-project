"""Builds the ``vllm`` server command line from config (no vLLM code of ours; ARCH §2, §6 v1.5, ADR-012).

**Separate venv.** vLLM runs from its own interpreter (``requirements/vllm.txt``: vllm 0.7.3, torch 2.5.1+cu124,
transformers 4.49.0), as the server process only. ``llmserve serve`` (main venv) imports nothing heavy: it builds the
command and ``os.execve``s it, so the runner's child pid *is* vLLM's pid (telemetry and ``stop()`` need no changes).
The load generator, telemetry, metrics and analysis stay in the main venv: the measurement path is the same for every
backend (ARCH §1).

**Fair settings (SPEC 6.2 v1.5).** CUDA graphs on (no ``--enforce-eager``, except a labelled ablation, enforced by the
config); V0 engine pinned (``VLLM_USE_V1=0``, the 0.7.3 default, stated so that it cannot drift); decoding is pure
greedy, ``repetition_penalty`` 1.0 and no sampling defaults from the checkpoint's ``generation_config``. In vLLM 0.7.3
(read at tag v0.7.3, ``ModelConfig.get_diff_sampling_param``) the checkpoint's generation_config is ignored unless
``--generation-config`` is set, which we never set; we also pass ``--override-generation-config`` with the §4.3 values
(``DECODING``), because then the server logs ``Overwriting default chat sampling param with: {...}`` at start-up: a
log line that proves the served decoding parameters (P5-AC1; ``parse_server_log`` extracts it).

**Prompt parity.** Our HF backends render the prompt with the tokenizer's chat template and the model config's
``chat_template_kwargs`` (Llama: ``date_string`` pinned, because the 3.x template otherwise embeds today's date).
vLLM renders server-side from the request's ``messages``, and the client is not changed per backend (ARCH §1), so the
launcher writes a *pinned template* (the tokenizer's template with those kwargs set by ``{% set %}`` statements in
front) and passes ``--chat-template``. ``tests/test_vllm_launcher.py`` checks that it renders byte-identically to the
HF path.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

from llmserve.config import ModelConfig, VllmBackendConfig

# SPEC 4.3: greedy, no penalties. top_k -1 and min_p 0 are vLLM's "off" values.
DECODING = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}


def pinned_chat_template(template: str, kwargs: dict[str, str]) -> str:
    """The tokenizer's chat template with ``kwargs`` defined up front, so the template's own
    ``{% if date_string is not defined %}`` fallback (today's date) never runs."""
    head = "".join('{%- set ' + k + ' = ' + json.dumps(str(v)) + ' %}' for k, v in sorted(kwargs.items()))
    return head + template


def write_pinned_template(root: Path, model: ModelConfig) -> Path:
    """Write the pinned template under ``data/vllm/`` (gitignored); the file name carries its sha256 prefix."""
    from llmserve import prompts

    tok, _ = prompts.load_tokenizer(model)
    template = tok.chat_template
    if not isinstance(template, str):
        raise RuntimeError(f"{model.id}: the tokenizer has no single chat template string")
    text = pinned_chat_template(template, dict(model.chat_template_kwargs))
    out = root / "data" / "vllm" / f"chat_template-{hashlib.sha256(text.encode()).hexdigest()[:12]}.jinja"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return out


def build_command(cfg: VllmBackendConfig, model: ModelConfig, *, python: str, port: int,
                  chat_template: Path | None) -> list[str]:
    """The ``vllm.entrypoints.openai.api_server`` command line for ``cfg`` (pure function: unit-tested)."""
    cmd = [python, "-u", "-m", "vllm.entrypoints.openai.api_server",
           "--model", model.id, "--served-model-name", model.id,
           "--dtype", model.dtype if model.dtype != "auto" else "float16",
           "--host", cfg.host, "--port", str(port),
           "--max-model-len", str(cfg.max_model_len), "--max-num-seqs", str(cfg.max_num_seqs),
           "--gpu-memory-utilization", f"{cfg.gpu_memory_utilization:g}",
           "--seed", str(cfg.seed),
           "--enable-prefix-caching" if cfg.enable_prefix_caching else "--no-enable-prefix-caching",
           "--override-generation-config", json.dumps(DECODING, sort_keys=True),
           "--disable-log-requests",  # one line per request would flood server.log at high rates
           "--uvicorn-log-level", "warning"]  # silences the per-request access log (INFO) only
    if model.revision:
        cmd += ["--revision", model.revision]
    tok_repo = model.tokenizer or model.id
    if tok_repo != model.id:
        cmd += ["--tokenizer", tok_repo]
        if model.tokenizer_revision:
            cmd += ["--tokenizer-revision", model.tokenizer_revision]
    elif model.revision:  # the weights repo is its own tokenizer: pin that too (vLLM would follow `main` otherwise)
        cmd += ["--tokenizer-revision", model.revision]
    if cfg.quantization:
        cmd += ["--quantization", cfg.quantization]
    if cfg.enable_chunked_prefill is not None:
        cmd += [f"--enable-chunked-prefill={'true' if cfg.enable_chunked_prefill else 'false'}"]
    if cfg.max_num_batched_tokens is not None:
        cmd += ["--max-num-batched-tokens", str(cfg.max_num_batched_tokens)]
    if cfg.tensor_parallel_size > 1:  # P7 O4(a): one worker process per GPU, NCCL all-reduce between them
        cmd += ["--tensor-parallel-size", str(cfg.tensor_parallel_size)]
    if cfg.enforce_eager:  # a labelled ablation only (the config refuses it otherwise)
        cmd += ["--enforce-eager"]
    if chat_template is not None:
        cmd += ["--chat-template", str(chat_template)]
    return cmd


def server_env(base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    env.update({"VLLM_USE_V1": "0", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
    return env


def exec_server(cfg: VllmBackendConfig, model: ModelConfig, root: Path, port: int) -> None:
    """Replace this process by the vLLM server (``llmserve serve`` for a vllm backend). Never returns."""
    python = Path(cfg.python)
    python = python if python.is_absolute() else root / python
    if not python.exists():
        raise FileNotFoundError(f"vLLM venv interpreter not found: {python} (platforms/kaggle/setup.sh creates it)")
    template = None if model.role == "fake" else write_pinned_template(root, model)  # fake: stub server in tests
    cmd = build_command(cfg, model, python=str(python), port=port, chat_template=template)
    print("vllm command:", " ".join(cmd), flush=True)
    print(f"vllm pinned chat template: {template.name if template else None} "
          f"(chat_template_kwargs {dict(model.chat_template_kwargs)})", flush=True)
    os.execve(cmd[0], cmd, server_env())


# --- what the server tells us ------------------------------------------------------------------------------------

def stack_versions(python: str | Path, timeout_s: float = 120) -> dict[str, str]:
    """Versions of the vLLM venv's stack (``meta.json`` records both stacks, ARCH 6 v1.5). Empty if unreachable."""
    code = ("import importlib.metadata as m, json, sys\n"
            "libs = ['vllm', 'torch', 'transformers', 'tokenizers', 'xformers', 'triton', 'autoawq', 'fastapi',"
            " 'uvicorn', 'numpy']\n"
            "out = {'python': sys.version.split()[0]}\n"
            "for l in libs:\n"
            "    try: out[l] = m.version(l)\n"
            "    except m.PackageNotFoundError: pass\n"
            "print(json.dumps(out))\n")
    try:
        res = subprocess.run([str(python), "-c", code], capture_output=True, text=True, timeout=timeout_s, check=True)
        return json.loads(res.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}


_SAMPLING_RE = re.compile(r"Overwriting default chat sampling param with: (\{.*\})")
_BLOCKS_RE = re.compile(r"# (?:GPU|cuda) blocks: (\d+), # CPU blocks: (\d+)")  # 0.7.3: "# cuda blocks"
_CONC_RE = re.compile(r"Maximum concurrency for (\d+) tokens per request: ([0-9.]+)x")
_WEIGHTS_RE = re.compile(r"Loading model weights took ([0-9.]+) GB")
_MEM_RE = re.compile(r"total_gpu_memory \(([0-9.]+)GiB\) x gpu_memory_utilization \(([0-9.]+)\) = ([0-9.]+)GiB")
_BREAK_RE = re.compile(r"model weights take ([0-9.]+)GiB; non_torch_memory takes ([0-9.]+)GiB; PyTorch activation "
                       r"peak memory takes ([0-9.]+)GiB; the rest of the memory reserved for KV Cache is ([0-9.]+)GiB")
_GRAPH_RE = re.compile(r"Graph capturing finished in (\d+) secs, took ([0-9.]+) GiB")
_INIT_RE = re.compile(r"init engine \(profile, create kv cache, warmup model\) took ([0-9.]+) seconds")


def parse_server_log(text: str) -> dict:
    """Facts P5 records from a vLLM server log (``None`` where the line is absent; never guessed).

    - ``sampling_defaults``: the served decoding parameters (the override line, see the module docstring);
    - ``gpu_blocks`` / ``cpu_blocks`` and ``max_concurrency``: the KV-cache capacity (``# cuda blocks`` in 0.7.3;
      ``parse_metrics`` also reads ``num_gpu_blocks`` from ``vllm:cache_config_info``);
    - ``memory_gib``: vLLM's budget after profiling (weights, non-torch, activation peak, KV cache; GiB), the F4 source;
    - ``weights_gb``: GPU memory the loaded weights take;
    - ``kernel_lines``: every line that names a quantisation kernel or an attention backend (the INT4 kernel vLLM
      selects on sm75, P5-AC3, is read from these by a person and recorded in the analysis note);
    - ``cuda_graph``: capture time and memory, or ``None`` when graphs were not captured (eager);
      ``eager_fallback_line`` is set if vLLM fell back to eager mode by itself (a silent fair-settings breach);
    - ``init_engine_s``: vLLM's own start-up time (profile + KV allocation + warm-up)."""
    out: dict = {"sampling_defaults": None, "gpu_blocks": None, "cpu_blocks": None, "max_concurrency": None,
                 "weights_gb": None, "memory_gib": None, "kernel_lines": [], "cuda_graph": None, "init_engine_s": None,
                 "chunked_prefill_line": None, "eager_fallback_line": None}
    if m := _SAMPLING_RE.search(text):
        try:
            out["sampling_defaults"] = json.loads(m.group(1).replace("'", '"'))
        except ValueError:
            out["sampling_defaults"] = {"unparsed": m.group(1)}
    if m := _BLOCKS_RE.search(text):
        out["gpu_blocks"], out["cpu_blocks"] = int(m.group(1)), int(m.group(2))
    if m := _CONC_RE.search(text):
        out["max_concurrency"] = {"tokens_per_request": int(m.group(1)), "x": float(m.group(2))}
    if (m := _MEM_RE.search(text)) and (b := _BREAK_RE.search(text)):  # vLLM's own memory budget (F4, P5-AC4)
        out["memory_gib"] = {"total_gpu": float(m.group(1)), "gpu_memory_utilization": float(m.group(2)),
                             "budget": float(m.group(3)), "weights": float(b.group(1)),
                             "non_torch": float(b.group(2)), "activation_peak": float(b.group(3)),
                             "kv_cache": float(b.group(4))}
    if m := _WEIGHTS_RE.search(text):
        out["weights_gb"] = float(m.group(1))
    if m := _GRAPH_RE.search(text):
        out["cuda_graph"] = {"seconds": int(m.group(1)), "gib": float(m.group(2))}
    if m := _INIT_RE.search(text):
        out["init_engine_s"] = float(m.group(1))
    for line in text.splitlines():
        low = line.lower()
        # vLLM 0.7.3 names the INT4 path by these lines (read at tag v0.7.3): "convertible to awq_marlin ... Using
        # awq_marlin kernel" when the Marlin kernel applies (needs sm80), else "<method> quantization is not fully
        # optimized yet" for the plain awq / gptq kernels, plus "Using XFormers backend." for attention
        if ("convertible to" in low or "not fully optimized" in low or " backend." in low
                or ("kernel" in low and ("awq" in low or "gptq" in low or "marlin" in low))):
            out["kernel_lines"].append(line.strip()[:300])
        if "fallback to the eager mode" in low and out["eager_fallback_line"] is None:
            out["eager_fallback_line"] = line.strip()[:300]
        if "hunked prefill" in line and out["chunked_prefill_line"] is None:
            out["chunked_prefill_line"] = line.strip()[:300]
    return out


_METRIC_RE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)\s*$')


def parse_metrics(text: str) -> dict:
    """Prometheus text of vLLM ``/metrics`` -> {"gauges": {...}, "cache_config": {...}} for what P5 reports: KV block
    count, block size and ``gpu_memory_utilization`` (``vllm:cache_config_info`` labels), the GPU prefix-cache hit rate,
    cache usage and request / token counters."""
    wanted = {"vllm:gpu_prefix_cache_hit_rate", "vllm:gpu_cache_usage_perc", "vllm:num_requests_running",
              "vllm:num_requests_waiting", "vllm:num_preemptions_total", "vllm:prompt_tokens_total",
              "vllm:generation_tokens_total"}
    gauges: dict[str, float] = {}
    cache: dict[str, str] | None = None
    success: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        m = _METRIC_RE.match(line.strip())
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", m.group(3)
        if name == "vllm:cache_config_info":
            cache = dict(re.findall(r'(\w+)="([^"]*)"', labels))
        elif name in wanted:
            gauges[name.removeprefix("vllm:")] = float(val)
        elif name == "vllm:request_success_total":
            success[(re.search(r'finished_reason="([^"]*)"', labels) or [None, "?"])[1]] = float(val)
    return {"source": "vllm /metrics", "gauges": gauges, "cache_config": cache, "request_success": success or None}


def server_facts(cfg: VllmBackendConfig, metrics: dict | None, log: dict) -> dict:
    """What P5-AC1 asks every vLLM run to record, from the config, ``/metrics`` (``parse_metrics``) and the parsed
    server log (``parse_server_log``): KV-cache capacity (blocks, tokens), ``gpu_memory_utilization``,
    ``max_num_seqs``, ``max_model_len``, the chunked-prefill state, prefix caching, CUDA graphs and the served
    decoding parameters. A value the server did not report is ``None``, never guessed."""
    cc = (metrics or {}).get("cache_config") or {}
    raw = cc.get("num_gpu_blocks", "None")
    blocks = int(raw) if raw not in ("None", "") else log.get("gpu_blocks")
    block = int(cc["block_size"]) if cc.get("block_size") else None
    if cfg.enable_chunked_prefill is not None:
        chunked = cfg.enable_chunked_prefill
    else:  # V0 default: off unless max_model_len > 32k (arg_utils); vLLM logs a line only when it is on
        chunked = log.get("chunked_prefill_line") is not None
    return {
        "engine": "vllm V0 (VLLM_USE_V1=0)", "gpu_blocks": blocks, "block_size": block,
        "kv_capacity_tokens": blocks * block if blocks is not None and block else None,
        "gpu_memory_utilization": cfg.gpu_memory_utilization, "max_num_seqs": cfg.max_num_seqs,
        "max_model_len": cfg.max_model_len, "chunked_prefill": chunked,
        "chunked_prefill_source": "config" if cfg.enable_chunked_prefill is not None
        else "vLLM default (V0, max_model_len <= 32k: off unless the server logged it)",
        "enable_prefix_caching": cfg.enable_prefix_caching, "quantization": cfg.quantization,
        "cuda_graphs": log.get("cuda_graph") is not None and not cfg.enforce_eager,
        "enforce_eager": cfg.enforce_eager, "eager_ablation": cfg.eager_ablation,
        "served_decoding": log.get("sampling_defaults"), "weights_gb": log.get("weights_gb"),
        "prefix_cache_hit_rate": ((metrics or {}).get("gauges") or {}).get("gpu_prefix_cache_hit_rate"),
    }


# --- profiler window (SPEC 8.1, P5-AC4) ---------------------------------------------------------------------------

def profile_window(base: str, *, start_s: float, duration_s: float, poll_s: float = 0.1, give_up_s: float = 900.0,
                   result: dict | None = None) -> None:
    """Open one ``torch.profiler`` window on a running vLLM server: wait for the first request to have been processed
    (``vllm:prompt_tokens_total`` > 0, the analogue of "armed at the first token" in our own servers), wait
    ``start_s``, POST ``/start_profile``, wait ``duration_s``, POST ``/stop_profile``. vLLM writes the trace into
    ``VLLM_TORCH_PROFILER_DIR`` (set by ``llmserve serve --profile-dir``). Blocking; the runner calls it in a thread.
    ``result`` (a dict) receives ``started`` / ``stopped`` / ``error`` for the run's notes."""
    import httpx

    res = result if result is not None else {}
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < give_up_s:
            try:
                m = parse_metrics(httpx.get(base + "/metrics", timeout=2).text)
                if (m["gauges"].get("prompt_tokens_total") or 0) > 0:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(poll_s)
        else:
            res["error"] = "no request seen before give_up_s"
            return
        time.sleep(start_s)
        httpx.post(base + "/start_profile", timeout=60).raise_for_status()
        res["started"] = time.monotonic() - t0
        time.sleep(duration_s)
        httpx.post(base + "/stop_profile", timeout=300).raise_for_status()  # writing the trace can take a while
        res["stopped"] = time.monotonic() - t0
    except Exception as e:  # never break the run: the run just has no trace (reported in the log)
        res["error"] = f"{type(e).__name__}: {e}"[:300]


def start_profile_thread(base: str, *, start_s: float, duration_s: float) -> tuple[threading.Thread, dict]:
    result: dict = {}
    th = threading.Thread(target=profile_window, args=(base,), kwargs={"start_s": start_s, "duration_s": duration_s,
                                                                         "result": result}, daemon=True)
    th.start()
    return th, result


# --- between runs --------------------------------------------------------------------------------------------------

def gpu_memory_used_mb(index: int = 0) -> float | None:
    """Used memory of one GPU in MB from ``nvidia-smi`` (None when unavailable)."""
    try:
        cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(index)]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=True).stdout.strip()
        return float(out.splitlines()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def wait_gpu_idle(index: int = 0, *, limit_mb: float = 1500.0, timeout_s: float = 180.0, poll_s: float = 1.0,
                  query=gpu_memory_used_mb, sleep=time.sleep) -> float | None:
    """Block until the GPU's used memory is below ``limit_mb`` (an idle T4 reports ~450 MB, P2 smoke test). Every run
    restarts the server (SPEC 7.1), and vLLM claims ``gpu_memory_utilization`` of the card at start: it refuses to start
    while the previous server's engine process is still releasing its memory. Returns the last reading (None if
    nvidia-smi is unavailable: nothing to wait for); raises TimeoutError if the memory is not freed."""
    waited = 0.0
    while True:
        used = query(index)
        if used is None or used < limit_mb:
            return used
        if waited >= timeout_s:
            raise TimeoutError(f"GPU {index} still holds {used:.0f} MB after {timeout_s:.0f} s: a previous server is "
                               "still running")
        sleep(poll_s)
        waited += poll_s
