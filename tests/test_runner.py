"""Runner end to end with the fake backend (P2-AC4 harness path, P2-AC10 fresh state; ARCH §7 integration)."""

import csv
import json
import shutil
import socket
import subprocess
from pathlib import Path

import pytest

from llmserve import cli, config, runner, schema
from llmserve.workload import fleurs, traces

REPO = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A tiny repo: configs, an 80-row synthetic manifest, a trace, a git commit."""
    root = tmp_path / "repo"
    (root / "configs" / "models").mkdir(parents=True)
    (root / "configs" / "backends").mkdir()
    (root / "configs" / "experiments").mkdir()
    (root / "pyproject.toml").write_text("")
    shutil.copy(REPO / "configs" / "prompt.yaml", root / "configs" / "prompt.yaml")
    shutil.copy(REPO / "configs" / "models" / "fake.yaml", root / "configs" / "models" / "fake.yaml")
    port = free_port()
    (root / "configs" / "backends" / "fake.yaml").write_text(
        f"name: fake\nport: {port}\nprefill_ms: 10\nper_token_ms: 2\noutput_tokens: 5\n")
    rows = [{"sample_id": f"test-{k:06d}", "fleurs_id": k, "split": "test", "en_text": f"Sentence {k}.",
             "hi_ref": f"वाक्य {k}।", "audio_path": "a.wav", "audio_seconds": 1.0, "en_words": 2} for k in range(80)]
    m = fleurs.manifest_path(root, "test")
    m.parent.mkdir(parents=True)
    m.write_bytes(fleurs.manifest_bytes(rows))
    h, body = traces.make_trace(rows, fleurs.sha256_file(m), "text", 20.0, 30, 1)
    tpath = traces.write_trace(root / "results" / "traces", h, body)
    (root / "configs" / "experiments" / "e.yaml").write_text(f"""exp_id: it-fake
phase: 2
backend: configs/backends/fake.yaml
model: configs/models/fake.yaml
workload:
  mode: text
  trace: {tpath.relative_to(root)}
slo: text
repeats: 3
loadgen:
  request_timeout_s: 30
telemetry:
  enabled: true
  hz: 10
sweep:
  start_rps: 20
  n_requests: 60
  seed: 1
""")
    (root / ".gitignore").write_text("data/\n")
    for cmd in (["git", "init", "-q"], ["git", "add", "-A"],
                ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"]):
        subprocess.run(cmd, cwd=root, check=True)
    monkeypatch.chdir(root)
    return root


def test_run_produces_three_valid_fresh_runs(repo):
    assert cli.main(["run", "--config", "configs/experiments/e.yaml"]) == 0
    runs = sorted((repo / "results" / "it-fake").iterdir())
    # SPEC 7.1: a run with P99 send lag > 10 ms is invalid, kept, and re-run. With 30 requests, P99 is about the worst
    # send, so a single machine pause can invalidate a run on a busy dev Mac: then there are more than 3 run dirs, and
    # exactly 3 must be valid.
    valid = [rd for rd in runs if json.loads((rd / "summary.json").read_text())["send_lag_ms"]["valid"]]
    assert len(valid) == 3 and len(runs) <= 3 + 2
    pids = set()
    for rd in runs:
        assert {"meta.json", "requests.jsonl", "summary.json", "gpu.csv", "server.log", "quality.json"} <= {
            p.name for p in rd.iterdir()}
        assert schema.validate_run_dir(rd) == {"requests": 30}
        meta = json.loads((rd / "meta.json").read_text())
        summ = json.loads((rd / "summary.json").read_text())
        q = json.loads((rd / "quality.json").read_text())
        assert meta["backend_state"]["method"] == "restart"  # spec v1.1: fresh state per repeat
        pids.add(meta["backend_state"]["server_pid"])
        assert meta["trace_id"].startswith("text-r20-n30-s1-") and meta["offered_rps"] == 20.0
        assert meta["git_dirty"] is False and meta["platform"] in ("mac", "other", "kaggle")
        assert "torch_cuda" in meta["hardware"]  # torch's CUDA runtime, separate from the driver's (P2 note 8)
        assert "gpu_uuids" in meta["hardware"] and "backend_gpu" in meta["hardware"]  # v1.3 (SPEC 7.2)
        assert summ["n_warmup_excluded"] == 20 and summ["n_measured"] == 10 and summ["n_ok"] == 10
        assert summ["slo"]["meets"] or not summ["send_lag_ms"]["valid"]
        assert summ["gpu"]["n_samples"] > 0 and summ["backend"]["after"]["requests_done"] == 30
        assert summ["latency"]["tpot_s"]["p50"] == pytest.approx(0.002, abs=0.002)
        recs = [json.loads(x) for x in (rd / "requests.jsonl").read_text().splitlines()]
        assert all(r["n_out"] == 5 for r in recs)  # whitespace counter on " ok" x 5
        assert q["n_scored"] == 30 and q["all"]["chrf_pp"] is not None
    assert len(pids) == len(runs)  # a new server process for every repeat
    index = list(csv.DictReader(open(repo / "results" / "runs_index.csv")))
    assert [r["run_id"] for r in index] == [r.name for r in runs]


def test_run_sweep_wiring_with_simulated_runs(repo, monkeypatch):
    """run_sweep: one trace per probe rate (same seed), probes through run_once, sweep.json written. The runs are
    simulated (no wall clock) so this stays fast; the real-server accuracy check is test_sweep_real_fake_backend."""
    from llmserve.analysis import capacity, metrics

    seen = []

    def fake_run_once(exp, *, repeat, trace_path, **kw):
        h, rows = traces.load_trace(trace_path)
        seen.append((h["rate_rps"], repeat, h["seed"], h["n_requests"]))
        recs = capacity.simulate_sequential([r["t_offset_s"] for r in rows], 0.05, 0.01, 0.005, 9)
        s = metrics.summarize(recs, n_total=len(rows), slo=metrics.TEXT_SLO, run_id=f"r{len(seen)}", exp_id="e")
        return Path("x"), s

    monkeypatch.setattr(runner, "run_once", fake_run_once)
    exp = config.load_experiment(repo / "configs" / "experiments" / "e.yaml")
    res = json.loads(runner.run_sweep(exp, log=lambda s: None).read_text())
    lo, hi = res["bracket_rps"]
    assert lo < hi and res["capacity_users"] == 10 * lo
    assert {s[2] for s in seen} == {1} and {s[3] for s in seen} == {60}  # sweep seed and n
    assert len(list((repo / "results" / "traces").glob("text-r*-n60-s1-*.jsonl"))) == len({s[0] for s in seen})


@pytest.mark.slow
def test_sweep_real_fake_backend_recovers_md1_capacity(repo):
    """P2-AC5 with the real server process and wall clock: S = 20 + 16*5 = 100 ms, n = 200 per probe.
    Expected capacity lambda* = 8.59 req/s from the M/D/1 waiting-time distribution (derivation in
    tests/test_capacity.py). Takes ~5 minutes: run with `pytest -m slow`."""
    from llmserve.analysis import capacity

    rows = [{"sample_id": f"test-{k:06d}", "fleurs_id": k, "split": "test", "en_text": f"Sentence {k}.",
             "hi_ref": f"वाक्य {k}।", "audio_path": "a.wav", "audio_seconds": 1.0, "en_words": 2} for k in range(265)]
    fleurs.manifest_path(repo, "test").write_bytes(fleurs.manifest_bytes(rows))
    b = repo / "configs" / "backends" / "fake.yaml"
    port = config.load_backend(b).port
    b.write_text(f"name: fake\nport: {port}\nprefill_ms: 20\nper_token_ms: 5\noutput_tokens: 17\n")
    e = repo / "configs" / "experiments" / "e.yaml"
    e.write_text(e.read_text().replace("start_rps: 20\n  n_requests: 60", "start_rps: 2\n  n_requests: 200"))
    h, body = traces.make_trace(rows, fleurs.sha256_file(fleurs.manifest_path(repo, "test")), "text", 2.0, 200, 1)
    t = traces.write_trace(repo / "results" / "traces", h, body)
    e.write_text("\n".join(f"  trace: {t.relative_to(repo)}" if ln.startswith("  trace:") else ln
                           for ln in e.read_text().splitlines()) + "\n")
    exp = config.load_experiment(e)
    res = json.loads(runner.run_sweep(exp).read_text())
    lam_star = capacity.md1_slo_capacity(0.100, 0.020)
    assert res["capacity_rps"] == pytest.approx(lam_star, rel=0.20)


def test_invalid_send_lag_is_rerun_and_top_up(repo, monkeypatch):
    """SPEC 7.1: an invalid run (P99 send lag > 10 ms) is kept and another repeat runs, until `repeats` are valid.
    `top_up` counts earlier valid runs on the same trace and adds only the missing ones."""
    calls = []
    validity = iter([True, False, True, True, False, True])

    def fake_run_once(exp, *, repeat, **kw):
        ok = next(validity)
        rd = repo / "results" / exp.exp_id / f"20261110T0000{len(calls):02d}-abcdef1"
        rd.mkdir(parents=True)
        h, _ = traces.load_trace(repo / exp.workload.trace)
        (rd / "meta.json").write_text(json.dumps({"trace_id": h["trace_id"]}))
        s = {"send_lag_ms": {"valid": ok, "p99": 3.0 if ok else 25.0}}
        (rd / "summary.json").write_text(json.dumps(s))
        calls.append((repeat, ok, kw["notes"]))
        return rd, s

    monkeypatch.setattr(runner, "run_once", fake_run_once)
    exp = config.load_experiment(repo / "configs" / "experiments" / "e.yaml")
    dirs = runner.run_experiment(exp, log=lambda s: None)
    assert [c[1] for c in calls] == [True, False, True, True] and len(dirs) == 4  # 3 valid + 1 invalid kept
    assert "re-run for invalid send lag" in calls[3][2]
    calls.clear()
    # top-up: 3 valid already exist -> nothing to do
    assert runner.run_experiment(exp, top_up=True, log=lambda s: None) == [] and calls == []


SMI_GPUS = """0, Tesla T4, 580.178.04, GPU-5e2fea6d-9a78-e298-5efa-156edfef96cf
1, Tesla T4, 580.178.04, GPU-a24b046b-6864-e238-4fb2-e44724c5fd96
"""


def test_gpu_identity_from_nvidia_smi():
    """SPEC 7.2 (v1.3): the UUID of every visible GPU, and which one the backend used (Kaggle hands out different
    physical T4s; P3 batch A and B ran on different cards)."""
    gpus = runner.parse_gpu_query(SMI_GPUS)
    assert [g["uuid"] for g in gpus] == ["GPU-5e2fea6d-9a78-e298-5efa-156edfef96cf",
                                         "GPU-a24b046b-6864-e238-4fb2-e44724c5fd96"]
    assert gpus[0]["name"] == "Tesla T4" and gpus[0]["driver"] == "580.178.04" and gpus[1]["index"] == 1
    assert runner.backend_gpu(gpus, "cuda") == {"index": 0, "uuid": gpus[0]["uuid"]}
    assert runner.backend_gpu(gpus, "cuda:1") == {"index": 1, "uuid": gpus[1]["uuid"]}
    assert runner.backend_gpu(gpus, "mps") is None and runner.backend_gpu([], "cuda") is None
    assert runner.parse_gpu_query("") == []


def test_meta_schema_accepts_gpu_identity():
    hw = {"gpu_name": "Tesla T4", "gpu_count": 2, "driver": "580", "cuda": "13.0", "torch_cuda": "12.1",
          "cpu": "x86_64", "memory_gb": 31.4, "gpu_uuids": ["GPU-a", "GPU-b"],
          "backend_gpu": {"index": 0, "uuid": "GPU-a"}}
    schema.Hardware.model_validate(hw)
    old = {k: v for k, v in hw.items() if k not in ("gpu_uuids", "backend_gpu")}
    schema.Hardware.model_validate(old)  # pre-v1.3 runs still validate


def test_versions_record_the_load_generators_http_client():
    """SPEC 7.2 (P5 verifier note 1): meta.json records every library on the measurement path. The load generator
    streams with aiohttp since P5 session 2, so its version must be recorded (httpx stays: the runner uses it too)."""
    from llmserve import runner

    v = runner.versions()
    assert "aiohttp" in v and "httpx" in v


def test_run_on_a_load_pool_trace(repo):
    """SPEC 4.1 v1.6: a text trace longer than the test manifest comes from the load pool; the run scores quality on
    the test rows only, and reports output length on all requests and on the test subset."""
    test_rows = fleurs.load_manifest(fleurs.manifest_path(repo, "test"))
    pool = test_rows + [{"sample_id": f"train-load-{k:06d}", "fleurs_id": 1000 + k, "split": "train",
                         "en_text": f"Load sentence {k}.", "hi_ref": None, "audio_path": None,
                         "audio_seconds": 1.0, "en_words": 3} for k in range(40)]
    mp = fleurs.manifest_path(repo, fleurs.LOAD)
    mp.write_bytes(fleurs.manifest_bytes(pool))
    h, body = traces.make_trace(pool, fleurs.sha256_file(mp), "text", 40.0, 100, 1)
    tpath = traces.write_trace(repo / "results" / "traces", h, body)
    exp = config.load_experiment(repo / "configs" / "experiments" / "e.yaml")
    run_dir, s = runner.run_once(exp, repeat=0, trace_path=tpath, log=lambda *_: None)
    schema.validate_run_dir(run_dir)
    q = json.loads((run_dir / "quality.json").read_text())
    n_test = sum(1 for r in body if r["sample_id"].startswith("test-"))
    assert q["n_scored"] == n_test and q["n_load_only"] == 100 - n_test
    assert s["test_subset"]["n"] <= n_test and s["drift"]["first_half"]["n"] + s["drift"]["second_half"]["n"] == \
        s["n_measured"]
    # a short trace may not come from the pool (SPEC 4.1 Scope)
    h2, body2 = traces.make_trace(pool, fleurs.sha256_file(mp), "text", 40.0, 50, 2)
    t2 = traces.write_trace(repo / "results" / "traces", h2, body2)
    with pytest.raises(ValueError, match="must come from test"):
        runner.run_once(exp, repeat=0, trace_path=t2, log=lambda *_: None)


def run_once_with_one_rerun_on_send_lag(exp, *, repeat, **kw):
    """``runner.run_once``, re-run once if the run's own send-lag check failed (P99 > 10 ms; SPEC 7.1: an invalid run
    is re-run), as the P2 AC3 send-lag tests do (``tests/test_loadgen.py::with_one_rerun_on_send_lag``).

    Under full-suite load the dev Mac has machine-wide pauses that can hit the load generator. Only the send-lag check
    triggers the re-run; every other assertion applies to the attempt returned, and two invalid attempts fail.
    """
    for k in range(2):
        run_dir, s = runner.run_once(exp, repeat=repeat, **kw)
        if s["send_lag_ms"]["valid"]:
            return run_dir, s
        print(f"attempt {k + 1}: P99 send lag {s['send_lag_ms']['p99']:.2f} ms > 10 ms"
              + ("; re-running once" if k == 0 else ""))
    raise AssertionError(f"P99 send lag {s['send_lag_ms']['p99']:.2f} ms in two attempts")


def _fake_attempts(monkeypatch, summaries):
    """Make runner.run_once return the given summaries in order; returns the list of calls made."""
    calls = []

    def fake_run_once(exp_, *, repeat, **kw):
        calls.append(repeat)
        return Path(f"run{len(calls)}"), summaries[len(calls) - 1]

    monkeypatch.setattr(runner, "run_once", fake_run_once)
    return calls


def _summ(lag_valid, n_ok=10, p99=3.0):
    return {"send_lag_ms": {"valid": lag_valid, "p99": p99}, "n_ok": n_ok, "n_measured": 10}


def test_one_rerun_helper_returns_a_valid_first_attempt(monkeypatch):
    calls = _fake_attempts(monkeypatch, [_summ(True)])
    run_dir, s = run_once_with_one_rerun_on_send_lag(None, repeat=0)
    assert calls == [0] and run_dir == Path("run1") and s["send_lag_ms"]["valid"]


def test_one_rerun_helper_reruns_once_on_send_lag_only(monkeypatch):
    calls = _fake_attempts(monkeypatch, [_summ(False, p99=14.2), _summ(True)])
    run_dir, s = run_once_with_one_rerun_on_send_lag(None, repeat=0)
    assert calls == [0, 0] and run_dir == Path("run2") and s["send_lag_ms"]["valid"]


def test_one_rerun_helper_fails_after_two_invalid_attempts(monkeypatch):
    calls = _fake_attempts(monkeypatch, [_summ(False, p99=14.2), _summ(False, p99=11.5), _summ(True)])
    with pytest.raises(AssertionError, match=r"P99 send lag 11\.50 ms in two attempts"):
        run_once_with_one_rerun_on_send_lag(None, repeat=0)
    assert calls == [0, 0]


def test_one_rerun_helper_does_not_rerun_other_failures(monkeypatch):
    """A failure that is not the send-lag check (here a failed request) is returned as is, for the caller to assert."""
    calls = _fake_attempts(monkeypatch, [_summ(True, n_ok=9), _summ(True)])
    _, s = run_once_with_one_rerun_on_send_lag(None, repeat=0)
    assert calls == [0] and s["n_ok"] == 9


def test_httpx_client_option(repo):
    """P6-AC0(b): `loadgen.client: httpx` runs the restored P2-P4 client; the choice is in meta.json."""
    e = repo / "configs" / "experiments" / "e.yaml"
    text = e.read_text().replace("  request_timeout_s: 30\n", "  request_timeout_s: 30\n  client: httpx\n")
    e.write_text(text)
    exp = config.load_experiment(e)
    run_dir, s = run_once_with_one_rerun_on_send_lag(exp, repeat=0, log=lambda *_: None)
    schema.validate_run_dir(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["config"]["loadgen"]["client"] == "httpx" and "httpx" in meta["versions"]
    assert s["n_ok"] == s["n_measured"] and s["send_lag_ms"]["valid"]
    with pytest.raises(config.ConfigError, match="single-process"):
        e.write_text(text.replace("  client: httpx\n", "  client: httpx\n  workers: 2\n"))
        config.load_experiment(e)


def test_windowed_recheck_sweep_both_tiers(repo, monkeypatch):
    """P6-AC0(c): a sweep with window_s draws n = window_trace_length(rate) per probe (the pool above the test size),
    re-checks bracket_rps, and judges the same runs for the relaxed tier (sweep-relaxed.json, no new runs)."""
    from llmserve.analysis import aggregate

    test_rows = fleurs.load_manifest(fleurs.manifest_path(repo, "test"))  # 80 rows in this tiny repo
    pool = test_rows + [{"sample_id": f"train-load-{k:06d}", "fleurs_id": 1000 + k, "split": "train",
                         "en_text": f"Load {k}.", "hi_ref": None, "audio_path": None, "audio_seconds": 1.0,
                         "en_words": 2} for k in range(2000)]
    fleurs.manifest_path(repo, fleurs.LOAD).write_bytes(fleurs.manifest_bytes(pool))
    e = repo / "configs" / "experiments" / "e.yaml"
    e.write_text(e.read_text().replace("  n_requests: 60\n", "  window_s: 60\n  bracket_rps: [5, 6]\n"
                                       "  also_relaxed: true\n"))
    exp = config.load_experiment(e)
    seen = []

    def fake_run_once(exp_, *, repeat, trace_path, **kw):
        h, rows = traces.load_trace(trace_path)
        seen.append((h["rate_rps"], h["n_requests"], h["manifest_sha256"]))
        ok = h["rate_rps"] <= 5.5
        blk = {"meets": ok}
        return None, {"run_id": f"r{len(seen)}", "send_lag_ms": {"valid": True}, "success_rate": 1.0,
                      "latency": {"ttft_s": {"p95": 0.2}, "tpot_s": {"p95": 0.05 if ok else 0.15}},
                      "slo": blk, "slo_relaxed": dict(blk), "early_stopped": False}

    monkeypatch.setattr(runner, "run_once", fake_run_once)
    p = runner.run_sweep(exp, log=lambda *_: None)
    strict = json.loads(p.read_text())
    relaxed = json.loads((p.parent / runner.RELAXED_SWEEP_FILE).read_text())
    assert strict["capacity_rps"] == relaxed["capacity_rps"] == 5.0
    assert strict["recheck"]["outcome"] == "bracket held" and relaxed["tier"] == "relaxed"
    assert len(seen) == 6  # 3 runs at 5 and at 6 req/s, shared by both tiers
    pool_sha = fleurs.sha256_file(fleurs.manifest_path(repo, fleurs.LOAD))
    assert {(r, n, m) for r, n, m in seen} == {(5.0, 334, pool_sha), (6.0, 400, pool_sha)}
    agg = aggregate.aggregate_experiment(repo / "results" / exp.exp_id) if (repo / "results" / exp.exp_id).is_dir() \
        else None
    assert agg is None or agg["sweep_relaxed"]["capacity_rps"] == 5.0
