"""Profiler window wired into the servers and the runner (P3-AC5). CPU-only traces here; GPU traces on Kaggle."""

import gzip
import json
import subprocess
import time

import pytest

from llmserve import cli, config, runner
from llmserve.profiling import window
from tests.test_runner import repo  # noqa: F401 (fixture)


def test_timed_profiler_arms_on_first_tick_and_gzips(tmp_path):
    logs = []
    tp = window.TimedProfiler(tmp_path, start_s=0.05, duration_s=2.0, arm_on_first_tick=True, gzip_output=True,
                              log=logs.append)
    time.sleep(0.2)  # time before the first tick does not count
    tp.tick()
    assert tp.state == "waiting"
    t_end = time.perf_counter() + 15.0  # the first profiler start in a process takes ~1 s (Kineto init)
    while tp.state != "done" and time.perf_counter() < t_end:
        tp.tick()
        time.sleep(0.005)
    assert tp.state == "done" and tp.path.name == "serving.pt.trace.json.gz"
    assert not (tmp_path / "serving.pt.trace.json").exists()
    with gzip.open(tp.path, "rt") as f:
        names = {e.get("name", "") for e in json.load(f)["traceEvents"]}
    assert any(n.startswith("ProfilerStep#") for n in names)  # one step per token inside the window
    assert tp.ticks_in_window >= 1 and any("window opened" in s for s in logs)


def test_server_command_carries_the_profile(repo):  # noqa: F811
    e = repo / "configs" / "experiments" / "e.yaml"
    e.write_text(e.read_text() + "profile:\n  start_s: 0.05\n  duration_s: 0.1\n")
    exp = config.load_experiment(e)
    cmd = runner.server_command(exp, 9000, repo / "t")
    assert cmd[cmd.index("--profile-dir") + 1] == str(repo / "t")
    assert cmd[cmd.index("--profile-start-s") + 1] == "0.05" and cmd[cmd.index("--profile-duration-s") + 1] == "0.1"
    assert "--profile-dir" not in runner.server_command(exp, 9000, None)


def test_profiled_fake_run_end_to_end(repo):  # noqa: F811
    """runner -> serve --profile-* -> engine ticks per token -> gzipped trace -> trace analysis in hta/.
    The fake backend's trace is CPU-only, so our summary says no GPU events and HTA records its error."""
    e = repo / "configs" / "experiments" / "e.yaml"
    text = e.read_text().split("sweep:")[0].replace("exp_id: it-fake", "exp_id: it-prof")
    e.write_text(text + "profile:\n  start_s: 0.05\n  duration_s: 0.2\n")
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "p"], cwd=repo, check=True)
    assert cli.main(["run", "--config", "configs/experiments/e.yaml"]) == 0
    for rd in sorted((repo / "results" / "it-prof").iterdir()):
        assert [p.name for p in (rd / "traces").iterdir()] == ["serving.pt.trace.json.gz"]
        log = (rd / "server.log").read_text()
        assert "profiler: window opened" in log and "profiler: window closed" in log
        busy = json.loads((rd / "hta" / "kernel_busy.json").read_text())
        assert busy["serving.pt.trace.json.gz"]["has_gpu_events"] is False
        assert (rd / "hta" / "error.txt").exists()  # HTA needs GPU kernels (expected on CPU)
        assert "profiled run" in json.loads((rd / "meta.json").read_text())["notes"]


def test_replay_validation_run_may_have_one_repeat(repo):  # noqa: F811
    e = repo / "configs" / "experiments" / "e.yaml"
    base = e.read_text().split("sweep:")[0]
    e.write_text(base.replace("repeats: 3", "repeats: 1"))
    with pytest.raises(config.ConfigError, match="repeats"):
        config.load_experiment(e)
    e.write_text(base.replace("repeats: 3", "repeats: 1\nreplay_validation: true"))
    assert config.load_experiment(e).repeats == 1
