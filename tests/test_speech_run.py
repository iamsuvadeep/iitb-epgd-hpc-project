"""P6-AC1/AC3 end to end without a GPU: `llmserve run` in speech mode starts the fake LLM, the fake ASR server and the
gateway, replays a speech trace open-loop (multipart audio), and writes a valid run with ASR text, WER and the per-stage
breakdown. Also the back_to_back speech path (the AC2 quality run)."""

import json
import shutil
import socket
import subprocess
from pathlib import Path

import numpy as np
import pytest

from llmserve import config, runner, schema
from llmserve.analysis import metrics
from llmserve.asr import server as asr
from llmserve.workload import fleurs, traces

REPO = Path(__file__).resolve().parents[1]
SR = 16_000


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def speech_repo(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    for d in ("configs/models", "configs/backends", "configs/experiments", "data/audio/test", "data/audio/dev"):
        (root / d).mkdir(parents=True)
    (root / "pyproject.toml").write_text("")
    shutil.copy(REPO / "configs" / "prompt.yaml", root / "configs" / "prompt.yaml")
    shutil.copy(REPO / "configs" / "models" / "fake.yaml", root / "configs" / "models" / "fake.yaml")
    rng = np.random.default_rng(0)
    words = ["the", "cat", "sat", "on", "a", "mat", "today"]
    for split, n in (("test", 40), ("dev", 30)):
        rows = []
        for k in range(n):
            p = root / "data" / "audio" / split / f"{split}{k}.wav"
            p.write_bytes(asr.write_wav_bytes(0.1 * rng.standard_normal(int(SR * (0.2 + 0.01 * k)))))
            en = " ".join(words[(k + j) % len(words)] for j in range(4)).capitalize() + "."
            rows.append({"sample_id": f"{split}-{k:06d}", "fleurs_id": (0 if split == "test" else 5000) + k,
                         "split": split, "en_text": en, "hi_ref": f"वाक्य {k}।",
                         "audio_path": f"data/audio/{split}/{split}{k}.wav", "audio_seconds": 0.2 + 0.01 * k,
                         "en_words": 4})
        m = fleurs.manifest_path(root, split)
        m.parent.mkdir(parents=True, exist_ok=True)
        m.write_bytes(fleurs.manifest_bytes(rows))
    lp, ap, gp = free_port(), free_port(), free_port()
    (root / "configs/backends/fake_llm.yaml").write_text(
        f"name: fake\nport: {lp}\nprefill_ms: 20\nper_token_ms: 5\noutput_tokens: 6\nengine: stepped\n")
    (root / "configs/backends/fake_asr.yaml").write_text(
        f"name: fake_asr\nport: {ap}\nbatching:\n  kind: dynamic\n  max_batch: 4\nfake:\n  base_ms: 30\n"
        "  per_item_ms: 5\n")
    m = fleurs.manifest_path(root, "test")
    h, body = traces.make_trace(fleurs.load_manifest(m), fleurs.sha256_file(m), "speech", 10.0, 40, 1)
    tpath = traces.write_trace(root / "results" / "traces", h, body)
    common = f"""phase: 6
backend: configs/backends/fake_llm.yaml
model: configs/models/fake.yaml
workload:
  mode: speech
  trace: {tpath.relative_to(root)}
slo: speech
telemetry:
  enabled: true
  hz: 10
speech:
  asr: configs/backends/fake_asr.yaml
  gateway_port: {gp}
"""
    (root / "configs/experiments/s.yaml").write_text("exp_id: it-speech\nrepeats: 3\n" + common)
    (root / "configs/experiments/b2b.yaml").write_text(
        "exp_id: it-speech-b2b\nrepeats: 3\nloadgen:\n  mode: back_to_back\n  warmup_split: dev\n  warmup_n: 5\n"
        "  warmup_seed: 1\n" + common)
    (root / ".gitignore").write_text("data/\n")
    for cmd in (["git", "init", "-q"], ["git", "add", "-A"],
                ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init"]):
        subprocess.run(cmd, cwd=root, check=True)
    monkeypatch.chdir(root)
    return root


def test_speech_run_end_to_end(speech_repo):
    exp = config.load_experiment(speech_repo / "configs/experiments/s.yaml")
    run_dir, s = runner.run_once(exp, repeat=0, log=lambda *_: None)
    schema.validate_run_dir(run_dir)
    recs = [json.loads(x) for x in (run_dir / "requests.jsonl").read_text().splitlines()]
    ok = [r for r in recs if r["status"] == "ok"]
    assert len(ok) == 40
    manifest = {m["sample_id"]: m for m in fleurs.load_manifest(fleurs.manifest_path(speech_repo, "test"))}
    for r in ok:
        assert r["asr_text"] == manifest[r["sample_id"]]["en_text"]  # the fake ASR's transcript
        assert r["t_upload_start_ns"] <= r["t_send_ns"] < r["t_asr_event_ns"] <= r["t_first_ns"] <= r["t_last_ns"]
        assert r["asr_timing"]["batch_size"] >= 1 and r["t_asr_ms"] >= 30
        v = metrics.speech_stage_values(r)
        assert v["ttft_speech_ms"] == pytest.approx(v["gateway_other_ms"] + v["asr_gateway_ms"] + v["llm_ttft_ms"])
    sp = s["speech"]
    assert sp["stages_ms"]["asr_compute_ms"]["p50"] >= 30 and 0 < sp["asr_share_of_ttft_p50"] <= 1
    assert s["slo"]["name"] == "speech" and s["slo_relaxed"] is None  # speech keeps only the speech SLO (SPEC 5.3)
    q = json.loads((run_dir / "quality.json").read_text())
    assert q["mode"] == "speech" and q["wer"] == pytest.approx(0.0)
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["config"]["speech"]["asr_config"]["name"] == "fake_asr"
    assert (run_dir / "asr.log").exists() and (run_dir / "gateway.log").exists()
    assert s["backend"]["asr"]["requests_done"] == 40 and s["backend"]["gateway"]["requests"] == 40


def test_speech_back_to_back(speech_repo):
    exp = config.load_experiment(speech_repo / "configs/experiments/b2b.yaml")
    run_dir, s = runner.run_once(exp, repeat=0, log=lambda *_: None)
    schema.validate_run_dir(run_dir)
    assert s["n_warmup_excluded"] == 5 and s["n_measured"] == 40 and s["n_ok"] == 40
    assert s["backend"]["asr"]["batch_size_hist"] == {"1": 45}  # back to back: never two utterances at once
    q = json.loads((run_dir / "quality.json").read_text())
    # the dev warm-up utterances are unknown to the fake ASR (empty transcripts): WER on the measured test rows only
    assert q["measured"]["n"] == 40 and q["wer_measured"] == pytest.approx(0.0) and q["wer"] > 0


def test_speech_config_rules(speech_repo):
    p = speech_repo / "configs/experiments/s.yaml"
    p.write_text(p.read_text().replace("slo: speech", "slo: text"))
    with pytest.raises(config.ConfigError, match="speech SLO"):
        config.load_experiment(p)
