"""CLI surface (ARCH §5) and the P1 subcommands end-to-end on local fixtures."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from llmserve import cli
from llmserve.analysis import metrics
from llmserve.workload import fleurs, traces

ARCH_COMMANDS = ["build-workload", "make-trace", "serve", "run", "sweep", "roofs", "analyze", "figures"]


def test_help_lists_every_arch_command():
    out = subprocess.run([sys.executable, "-m", "llmserve.cli", "--help"], capture_output=True, text=True,
                         check=True).stdout
    for c in ARCH_COMMANDS:
        assert c in out


def test_console_script_installed():
    exe = shutil.which("llmserve") or str(Path(sys.executable).parent / "llmserve")
    assert subprocess.run([exe, "--help"], capture_output=True).returncode == 0


@pytest.fixture
def fake_repo(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("")
    rows = [{"sample_id": f"test-{k:06d}", "fleurs_id": k, "split": "test", "en_text": "x", "hi_ref": "y",
             "audio_path": "a.wav", "audio_seconds": 1.0, "en_words": 1} for k in range(40)]
    m = fleurs.manifest_path(tmp_path, "test")
    m.parent.mkdir(parents=True)
    m.write_bytes(fleurs.manifest_bytes(rows))
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_make_trace_cli(fake_repo):
    assert cli.main(["make-trace", "--mode", "text", "--rate", "2", "--n", "30", "--seed", "3"]) == 0
    files = list((fake_repo / "results" / "traces").glob("*.jsonl"))
    assert len(files) == 1 and files[0].name.startswith("text-r2-n30-s3-")
    h, rows = traces.load_trace(files[0])
    assert h["manifest_sha256"] == fleurs.sha256_file(fleurs.manifest_path(fake_repo, "test"))
    # deterministic: a second call leaves the file byte-identical
    before = files[0].read_bytes()
    assert cli.main(["make-trace", "--mode", "text", "--rate", "2", "--n", "30", "--seed", "3"]) == 0
    assert files[0].read_bytes() == before


def test_make_trace_refuses_more_requests_than_samples(fake_repo, capsys):
    assert cli.main(["make-trace", "--mode", "text", "--rate", "1", "--n", "41", "--seed", "1"]) == 1
    assert "without replacement" in capsys.readouterr().err


def test_make_trace_needs_manifest(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").write_text("")
    monkeypatch.chdir(tmp_path)
    assert cli.main(["make-trace", "--mode", "text", "--rate", "1", "--n", "5", "--seed", "1"]) == 1


def test_validate_cli(tmp_path):
    fix = Path(__file__).parent / "fixtures" / "run_valid"
    run = tmp_path / "run"
    shutil.copytree(fix, run)
    recs = [json.loads(x) for x in (run / "requests.jsonl").read_text().splitlines()]
    (run / "summary.json").write_text(json.dumps(
        metrics.summarize(recs, n_total=2, slo=metrics.TEXT_SLO, run_id="20261110T093000-294e4ce",
                          exp_id="p1-fake-example")))
    assert cli.main(["validate", str(run)]) == 0
    (run / "summary.json").write_text("{}")
    assert cli.main(["validate", str(run)]) == 1


def test_roofs_is_implemented_and_has_its_options():
    # P3-AC2: no longer a stub. Only the parser is checked here: running it from the repo would write a real
    # run into results/ (tests/test_roofs.py runs it inside a temporary repo).
    args = cli.build_parser().parse_args(["roofs", "--device", "cpu", "--copy-mib", "8", "--sizes", "64"])
    assert args.func is cli.cmd_roofs and args.exp_id == "p3-roofs" and args.repeats == 3
