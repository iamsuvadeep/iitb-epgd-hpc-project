"""Smoke test (ARCH §7, marker `smoke`, opt-in): the real `WhisperEngine` on real FLEURS `test` audio, Whisper tiny on
the M1 CPU (`configs/backends/asr_whisper_dev.yaml`), batch 1 and batch 4.

Run with `.venv/bin/pytest -m smoke tests/test_smoke_whisper.py`. Needs the test audio
(`llmserve build-workload --split test --audio`) and Whisper tiny in the HF cache (~150 MB). Checks the code path the T4
runs (feature extractor → encoder → greedy decoder, language en, task transcribe): every file decodes with
`read_wav_bytes` (FLEURS ships 32-bit float WAVs at 16 kHz), transcripts are English text close to the references, a
batched call returns the same transcripts as single calls (greedy), and the server's HTTP upload route works on the
raw file bytes. Dev-only: no number from it is a result.
"""

from pathlib import Path

import pytest

from llmserve import config
from llmserve.asr import server as asr
from llmserve.eval import quality
from llmserve.workload import fleurs

pytestmark = pytest.mark.smoke
REPO = Path(__file__).resolve().parents[1]
N = 4


@pytest.fixture(scope="module")
def setup():
    mfile = fleurs.manifest_path(REPO, "test")
    if not mfile.exists():
        pytest.skip("no test manifest (llmserve build-workload --split test --audio)")
    rows = fleurs.load_manifest(mfile)[:N]
    if not all((REPO / r["audio_path"]).exists() for r in rows):
        pytest.skip("no test audio (llmserve build-workload --split test --audio)")
    eng = asr.build_engine(config.load_asr(REPO / "configs/backends/asr_whisper_dev.yaml"), REPO)
    info = eng.load()
    audio = [asr.read_wav_bytes((REPO / r["audio_path"]).read_bytes()) for r in rows]
    return eng, info, rows, audio


def test_whisper_single_calls_transcribe_english(setup):
    eng, info, rows, audio = setup
    assert info["n_mels"] == 80  # tiny; large-v3-turbo has 128
    texts = [eng.transcribe([a])[0][0] for a in audio]
    assert all(t.strip() for t in texts)
    for a, r in zip(audio, rows, strict=True):  # duration agrees with the manifest (num_samples / 16 000)
        assert abs(len(a) / fleurs.SAMPLE_RATE - r["audio_seconds"]) < 0.01
    w = quality.wer(texts, [r["en_text"] for r in rows], quality.whisper_english_normalizer())
    assert w < 0.35, (w, texts)  # tiny is weak, but English read speech is far below this


def test_whisper_batch_matches_single(setup):
    eng, _info, _rows, audio = setup
    single = [eng.transcribe([a])[0][0] for a in audio]
    batched, timing = eng.transcribe(audio)
    assert batched == single
    assert isinstance(timing, dict)


def test_asr_server_http_route_on_real_upload():
    """The upload path the gateway uses (ARCH 3.3 ``POST /v1/audio/transcriptions``, multipart ``file``): the raw
    FLEURS bytes, as the speech client sends them, decode and transcribe through the real server (batch 1)."""
    from fastapi.testclient import TestClient

    mfile = fleurs.manifest_path(REPO, "test")
    if not mfile.exists():
        pytest.skip("no test manifest")
    r = fleurs.load_manifest(mfile)[0]
    if not (REPO / r["audio_path"]).exists():
        pytest.skip("no test audio")
    cfg = config.load_asr(REPO / "configs/backends/asr_whisper_dev.yaml")
    with TestClient(asr.create_app(cfg, REPO)) as c:
        assert c.get("/health").status_code == 200
        resp = c.post("/v1/audio/transcriptions",
                      files={"file": ("a.wav", (REPO / r["audio_path"]).read_bytes(), "audio/wav")})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["text"].strip() and body["timing"]["batch_size"] == 1
        assert c.get("/stats").json()["requests_done"] >= 1
