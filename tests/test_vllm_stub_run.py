"""Runner end to end through the vLLM path, with a *stub* vLLM (P5-AC1 plumbing; no GPU, no vLLM).

``llmserve run`` -> ``llmserve serve`` (vllm backend) -> ``os.execve`` of the vLLM venv's interpreter -> the stub
``vllm.entrypoints.openai.api_server`` module, which parses the real command line, prints vLLM-0.7.3-shaped log
lines, serves our fake engine and a Prometheus ``/metrics``. The run must record the server facts (KV blocks, decoding,
settings), both stacks' versions and validate against the schema."""

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from llmserve import cli, schema
from tests.test_runner import free_port, repo  # noqa: F401 (fixture)

STUB = '''"""stub of vllm.entrypoints.openai.api_server for tests: same CLI, vLLM-shaped logs, fake engine."""
import argparse, json
import uvicorn
from fastapi import FastAPI, Response
from llmserve.backends.api import create_app
from llmserve.backends.fake import FakeEngine
from llmserve.config import FakeBackendConfig

ap = argparse.ArgumentParser()
for flag in ["--model", "--served-model-name", "--dtype", "--host", "--port", "--max-model-len", "--max-num-seqs",
             "--gpu-memory-utilization", "--seed", "--override-generation-config", "--uvicorn-log-level",
             "--revision", "--tokenizer", "--tokenizer-revision", "--quantization", "--chat-template",
             "--max-num-batched-tokens"]:
    ap.add_argument(flag)
ap.add_argument("--enable-prefix-caching", action=argparse.BooleanOptionalAction, default=False)
ap.add_argument("--enable-chunked-prefill", nargs="?")
ap.add_argument("--disable-log-requests", action="store_true")
ap.add_argument("--enforce-eager", action="store_true")
args = ap.parse_args()
print("INFO api_server.py] vLLM API server version 0.7.3-stub", flush=True)
print("INFO model_runner.py] Loading model weights took 6.0123 GB", flush=True)
print("INFO model_runner.py] Graph capturing finished in 20 secs, took 0.50 GiB", flush=True)
print("INFO serving_chat.py] Overwriting default chat sampling param with: "
      + str(json.loads(args.override_generation_config)), flush=True)
app = create_app(FakeEngine(FakeBackendConfig(name="fake", port=int(args.port), prefill_ms=5, per_token_ms=1,
                                              output_tokens=4)))
METRICS = (f'vllm:gpu_prefix_cache_hit_rate{{model_name="m"}} 0.5\\n'
           f'vllm:cache_config_info{{block_size="16",num_gpu_blocks="1234",'
           f'enable_prefix_caching="{args.enable_prefix_caching}"}} 1.0\\n')


COUNT = {"n": 0}


@app.get("/metrics")
def metrics():
    COUNT["n"] += 1  # the profile window waits for prompt_tokens_total > 0: pretend requests have started
    return Response(METRICS + f'vllm:prompt_tokens_total{{model_name="m"}} {COUNT["n"] * 10.0}\\n',
                    media_type="text/plain")


@app.post("/start_profile")
def start_profile():
    return Response(status_code=200)


def _export_trace():
    import gzip, os
    d = os.environ["VLLM_TORCH_PROFILER_DIR"]
    with gzip.open(os.path.join(d, "stub.pt.trace.json.gz"), "wt") as f:
        json.dump({"traceEvents": []}, f)


@app.post("/stop_profile")
def stop_profile():
    import os, threading, time
    delay = float(os.environ.get("STUB_EXPORT_DELAY_S", "0"))
    if delay:  # like vLLM 0.7.3: the API acknowledges at once, the worker exports the trace afterwards
        threading.Thread(target=lambda: (time.sleep(delay), _export_trace()), daemon=True).start()
    else:
        _export_trace()
    return Response(status_code=200)


uvicorn.run(app, host=args.host, port=int(args.port), log_level="warning")
'''


def test_vllm_path_end_to_end_with_a_stub_server(repo, tmp_path, monkeypatch):  # noqa: F811
    pkg = tmp_path / "stubpkg" / "vllm" / "entrypoints" / "openai"
    pkg.mkdir(parents=True)
    for d in (pkg, pkg.parent, pkg.parent.parent):
        (d / "__init__.py").write_text("")
    (pkg / "api_server.py").write_text(STUB)
    py = tmp_path / "vbin" / "python"  # the "vLLM venv interpreter": the test interpreter with the stub on its path
    py.parent.mkdir()
    src = Path(__file__).resolve().parents[1] / "src"
    py.write_text(f'#!/bin/sh\nPYTHONPATH="{tmp_path / "stubpkg"}:{src}" exec "{sys.executable}" "$@"\n')
    py.chmod(py.stat().st_mode | stat.S_IEXEC)

    port = free_port()
    (repo / "configs" / "backends" / "vllm.yaml").write_text(
        f"name: vllm\nport: {port}\nmodel: configs/models/fake.yaml\npython: {py}\nenable_prefix_caching: true\n"
        "max_num_seqs: 64\nmax_model_len: 1024\n")
    exp = (repo / "configs" / "experiments" / "e.yaml").read_text().replace(
        "backend: configs/backends/fake.yaml", "backend: configs/backends/vllm.yaml").replace(
        "exp_id: it-fake", "exp_id: it-vllm")
    # loadgen.workers: 2 exercises the sharded client through the real CLI (spawned workers re-import llmserve.cli)
    (repo / "configs" / "experiments" / "v.yaml").write_text(
        exp.split("sweep:")[0].replace("  request_timeout_s: 30", "  request_timeout_s: 30\n  workers: 2"))
    monkeypatch.setenv("PYTHONPATH", str(src))
    assert cli.main(["run", "--config", "configs/experiments/v.yaml"]) == 0
    runs = sorted(p for p in (repo / "results" / "it-vllm").iterdir() if p.is_dir())
    assert runs
    for rd in runs:
        schema.validate_run_dir(rd)  # a vLLM run without server_facts or server_versions would fail here
        s = json.loads((rd / "summary.json").read_text())
        meta = json.loads((rd / "meta.json").read_text())
        facts = s["backend"]["server_facts"]
        assert facts["gpu_blocks"] == 1234 and facts["block_size"] == 16 and facts["kv_capacity_tokens"] == 1234 * 16
        assert facts["max_num_seqs"] == 64 and facts["max_model_len"] == 1024
        assert facts["enable_prefix_caching"] is True and facts["cuda_graphs"] is True
        assert facts["chunked_prefill"] is False  # vLLM default for max_model_len <= 32k, nothing logged
        assert facts["served_decoding"] == {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
                                            "repetition_penalty": 1.0}
        assert facts["prefix_cache_hit_rate"] == 0.5 and facts["weights_gb"] == 6.0123
        assert s["backend"]["after"]["source"] == "vllm /metrics"
        assert "vllm" not in meta["versions"] and meta["server_versions"]["python"]
        assert meta["backend_state"]["method"] == "restart"
        assert meta["config"]["backend"]["name"] == "vllm" and meta["config"]["loadgen"]["workers"] == 2
        assert s["client"]["workers"] == 2 and s["send_lag_ms"]["n"] > 0
    assert os.environ.get("VLLM_USE_V1") is None  # the parent process environment is untouched
    # the post-run tools accept vLLM runs: `analyze` re-derives every summary, `figures` draws F2/F3 from results/ only
    assert cli.main(["analyze", "it-vllm"]) == 0
    assert cli.main(["figures"]) == 0


def test_vllm_profile_window_drives_start_and_stop(repo, tmp_path, monkeypatch):  # noqa: F811
    """A profiled vLLM run: the runner opens the window through /start_profile and /stop_profile, and the server was
    told where to write the trace (VLLM_TORCH_PROFILER_DIR = the run's traces/ dir)."""
    pkg = tmp_path / "stubpkg" / "vllm" / "entrypoints" / "openai"
    pkg.mkdir(parents=True)
    for d in (pkg, pkg.parent, pkg.parent.parent):
        (d / "__init__.py").write_text("")
    (pkg / "api_server.py").write_text(STUB)
    py = tmp_path / "vbin" / "python"
    py.parent.mkdir()
    src = Path(__file__).resolve().parents[1] / "src"
    py.write_text(f'#!/bin/sh\nPYTHONPATH="{tmp_path / "stubpkg"}:{src}" exec "{sys.executable}" "$@"\n')
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    (repo / "configs" / "backends" / "vllm.yaml").write_text(
        f"name: vllm\nport: {free_port()}\nmodel: configs/models/fake.yaml\npython: {py}\n")
    exp = (repo / "configs" / "experiments" / "e.yaml").read_text().replace(
        "backend: configs/backends/fake.yaml", "backend: configs/backends/vllm.yaml").replace(
        "exp_id: it-fake", "exp_id: it-vllm-prof").replace("repeats: 3", "repeats: 3\nprofile:\n  start_s: 0.1\n  "
                                                                       "duration_s: 0.2")
    (repo / "configs" / "experiments" / "vp.yaml").write_text(exp.split("sweep:")[0])
    monkeypatch.setenv("PYTHONPATH", str(src))
    assert cli.main(["run", "--config", "configs/experiments/vp.yaml"]) == 0
    runs = sorted(p for p in (repo / "results" / "it-vllm-prof").iterdir() if p.is_dir())
    assert runs and all(list((rd / "traces").glob("*.pt.trace.json.gz")) for rd in runs)


def test_vllm_profile_bracket_load_toggles_only_while_idle(repo, tmp_path, monkeypatch):  # noqa: F811
    """P7 (p7b): vLLM 0.7.3 with tensor_parallel_size 2 deadlocked when /start_profile arrived mid-step (no engine
    step after the window opened, every request timed out). ``bracket_load``: the window opens before the first
    request is sent and closes after the last response has arrived, so the engine is idle at both edges."""
    import json as _json

    from llmserve import config as _c

    pkg = tmp_path / "stubpkg" / "vllm" / "entrypoints" / "openai"
    pkg.mkdir(parents=True)
    for d in (pkg, pkg.parent, pkg.parent.parent):
        (d / "__init__.py").write_text("")
    (pkg / "api_server.py").write_text(STUB)
    py = tmp_path / "vbin" / "python"
    py.parent.mkdir()
    src = Path(__file__).resolve().parents[1] / "src"
    py.write_text(f'#!/bin/sh\nPYTHONPATH="{tmp_path / "stubpkg"}:{src}" exec "{sys.executable}" "$@"\n')
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    (repo / "configs" / "backends" / "vllm.yaml").write_text(
        f"name: vllm\nport: {free_port()}\nmodel: configs/models/fake.yaml\npython: {py}\n")
    exp = (repo / "configs" / "experiments" / "e.yaml").read_text().replace(
        "backend: configs/backends/fake.yaml", "backend: configs/backends/vllm.yaml").replace(
        "exp_id: it-fake", "exp_id: it-vllm-brk").replace("repeats: 3", "repeats: 3\nprofile:\n  bracket_load: true")
    (repo / "configs" / "experiments" / "vb.yaml").write_text(exp.split("sweep:")[0])
    monkeypatch.setenv("PYTHONPATH", str(src))
    # p7d: vLLM acknowledged /stop_profile before its workers exported, the runner stopped the server ~1 s later and
    # both TP ranks' traces were lost. The stub exports 2 s after the acknowledgement; the runner must wait for it.
    monkeypatch.setenv("STUB_EXPORT_DELAY_S", "2")
    monkeypatch.setenv("LLMSERVE_TRACE_SETTLE_S", "0.5")
    assert cli.main(["run", "--config", "configs/experiments/vb.yaml"]) == 0
    runs = sorted(p for p in (repo / "results" / "it-vllm-brk").iterdir() if p.is_dir())
    for rd in runs:
        assert list((rd / "traces").glob("*.pt.trace.json.gz"))
        w = _json.loads((rd / "profile_window.json").read_text())
        assert w["export"]["complete"] is True and w["export"]["n_expected"] == 1  # tensor_parallel_size 1 here
        assert w["export"]["files"] == ["stub.pt.trace.json.gz"] and w["export"]["wait_s"] >= 2.0
        recs = [_json.loads(x) for x in (rd / "requests.jsonl").read_text().splitlines()]
        assert w["mode"] == "bracket_load" and w["error"] is None
        assert w["start_ack_perf_ns"] < min(r["t_send_ns"] for r in recs)
        assert w["stop_sent_perf_ns"] > max(r["t_last_ns"] for r in recs if r["t_last_ns"])
    with pytest.raises(_c.ConfigError):  # one mode or the other
        (repo / "configs" / "experiments" / "bad.yaml").write_text(
            exp.split("sweep:")[0].replace("  bracket_load: true", "  bracket_load: true\n  start_s: 5"))
        _c.load_experiment(repo / "configs" / "experiments" / "bad.yaml")
