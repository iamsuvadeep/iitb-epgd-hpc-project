"""P6-AC1: ASR server (scheduler, WAV handling, fake engine) and the speech gateway (first event, prompt, LLM
forwarding), with fakes only (no Whisper, no GPU)."""

import asyncio
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from llmserve import config
from llmserve.asr import server as asr

SR = 16_000


def tone(seconds, f=440.0, amp=0.3):
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_wav_roundtrip_and_checks():
    x = tone(0.5)
    y = asr.read_wav_bytes(asr.write_wav_bytes(x))
    assert y.dtype == np.float32 and len(y) == len(x)
    assert np.max(np.abs(y - x)) < 1e-4
    with pytest.raises(ValueError, match="16000"):
        asr.read_wav_bytes(asr.write_wav_bytes(x, sr=8000))


def float_wav(x, sr=SR, channels=1, extensible=False, bits=32):
    """A WAV as FLEURS ships it: IEEE float (format tag 3), an 18-byte fmt chunk, a `fact` chunk before `data`.
    ``extensible``: the WAVE_FORMAT_EXTENSIBLE wrapper (tag 0xFFFE, subformat GUID starting with 3)."""
    import struct

    data = np.repeat(np.asarray(x, dtype="<f4")[:, None], channels, axis=1).tobytes() if bits == 32 else \
        np.repeat(np.asarray(x, dtype="<f8")[:, None], channels, axis=1).tobytes()
    ba = channels * bits // 8
    if extensible:
        guid = struct.pack("<IHH", 3, 0x0000, 0x0010) + bytes([0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71])
        fmt = struct.pack("<HHIIHHHHI", 0xFFFE, channels, sr, sr * ba, ba, bits, 22, bits, 0) + guid
    else:
        fmt = struct.pack("<HHIIHHH", 3, channels, sr, sr * ba, ba, bits, 0)
    chunks = (b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"fact" + struct.pack("<II", 4, len(x))
              + b"data" + struct.pack("<I", len(data)) + data)
    return b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks


def test_wav_ieee_float_as_fleurs_ships_it():
    """The FLEURS en_us WAVs are 32-bit IEEE float, mono, 16 kHz, with a `fact` chunk (P6: found when the audio was
    extracted). They are read without conversion loss; stereo is averaged; other rates and float64 are rejected."""
    x = tone(0.5)
    y = asr.read_wav_bytes(float_wav(x))
    assert y.dtype == np.float32 and np.array_equal(y, x)
    assert np.array_equal(asr.read_wav_bytes(float_wav(x, extensible=True)), x)
    assert np.allclose(asr.read_wav_bytes(float_wav(x, channels=2)), x)
    with pytest.raises(ValueError, match="16000"):
        asr.read_wav_bytes(float_wav(x, sr=8000))
    with pytest.raises(ValueError, match="32-bit"):
        asr.read_wav_bytes(float_wav(x, bits=64))
    with pytest.raises(ValueError, match="WAV"):
        asr.read_wav_bytes(b"not a wav file at all")


def test_take_batch_policies():
    jobs = [asr.AsrJob(audio=tone(0.1)) for _ in range(5)]
    none = config.AsrBatchNone(kind="none")
    dyn = config.AsrBatchDynamic(kind="dynamic", max_batch=4, max_wait_ms=0)
    assert asr.take_batch(jobs, none) == jobs[:1]
    assert asr.take_batch(jobs, dyn) == jobs[:4]  # FIFO, capped
    assert asr.take_batch([], dyn) == []


class SlowEngine:
    """Records every GPU call's batch size; each call takes 50 ms."""

    def __init__(self):
        self.calls = []

    def load(self):
        return {}

    def transcribe(self, audios):
        self.calls.append(len(audios))
        time.sleep(0.05)
        return [f"n{len(a)}" for a in audios], {"compute_ms": 50.0, "encoder_ms": None}


@pytest.mark.parametrize("kind,expect_max", [("none", 1), ("dynamic", 4)])
def test_scheduler_batches_only_when_dynamic(kind, expect_max):
    async def main():
        b = (config.AsrBatchNone(kind="none") if kind == "none"
             else config.AsrBatchDynamic(kind="dynamic", max_batch=4, max_wait_ms=0))
        eng = SlowEngine()
        s = asr.AsrScheduler(eng, b)
        await s.start()
        res = await asyncio.gather(*[s.submit(tone(0.01 * (k + 1))) for k in range(6)])
        st = s.stats()
        await s.stop()
        return eng.calls, res, st

    calls, res, st = asyncio.run(main())
    assert sum(calls) == 6 and max(calls) == expect_max
    assert [t for t, _ in res] == [f"n{int(0.01 * (k + 1) * SR)}" for k in range(6)]  # each job its own result
    assert all(tm["batch_size"] in calls and tm["queue_ms"] >= 0 for _, tm in res)
    assert st["requests_done"] == 6 and sum(int(k) * v for k, v in st["batch_size_hist"].items()) == 6
    if kind == "dynamic":
        assert calls == [4, 2]  # all 6 queued before the GPU thread was free: FIFO batches of <= 4


def test_dynamic_max_wait_collects_late_arrivals():
    async def main():
        eng = SlowEngine()
        s = asr.AsrScheduler(eng, config.AsrBatchDynamic(kind="dynamic", max_batch=8, max_wait_ms=30))
        await s.start()

        async def late(k):
            await asyncio.sleep(0.005 * k)
            return await s.submit(tone(0.01))

        await asyncio.gather(*[late(k) for k in range(3)])
        await s.stop()
        return eng.calls

    assert asyncio.run(main()) == [3]  # all three within the 30 ms window: one call


def _fake_repo(tmp_path, n=4):
    rows = []
    (tmp_path / "data" / "audio" / "test").mkdir(parents=True)
    for k in range(n):
        p = tmp_path / "data" / "audio" / "test" / f"a{k}.wav"
        p.write_bytes(asr.write_wav_bytes(tone(0.2 + 0.1 * k, f=300 + 50 * k)))
        rows.append({"sample_id": f"test-{k:06d}", "fleurs_id": k, "split": "test", "en_text": f"Sentence {k}.",
                     "hi_ref": f"वाक्य {k}।", "audio_path": f"data/audio/test/a{k}.wav",
                     "audio_seconds": 0.2 + 0.1 * k, "en_words": 2})
    m = tmp_path / "data" / "manifests" / "fleurs_en_hi_test.jsonl"
    m.parent.mkdir(parents=True)
    m.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return rows


def test_asr_http_api_with_fake_engine(tmp_path):
    rows = _fake_repo(tmp_path)
    cfg = config.AsrServerConfig(name="fake_asr", port=8200, fake=config.FakeAsrTiming(base_ms=5))
    with TestClient(asr.create_app(cfg, tmp_path)) as c:
        assert c.get("/health").status_code == 200
        audio = (tmp_path / rows[2]["audio_path"]).read_bytes()
        r = c.post("/v1/audio/transcriptions", files={"file": ("x.wav", audio, "audio/wav")})
        assert r.status_code == 200
        j = r.json()
        assert j["text"] == "Sentence 2." and j["timing"]["batch_size"] == 1 and j["audio_seconds"] == 0.4
        assert c.post("/v1/audio/transcriptions", files={"file": ("x.wav", b"junk", "audio/wav")}).status_code == 400
        assert c.get("/stats").json()["requests_done"] == 1


def test_config_rules():
    with pytest.raises(ValueError):
        config.AsrServerConfig(name="whisper", port=8200)  # needs a model
    with pytest.raises(ValueError):
        config.AsrServerConfig(name="fake_asr", port=8200)  # needs fake timing


def test_asrbench_bench_on_fake_engine(tmp_path):
    from llmserve.profiling import asrbench

    rows = _fake_repo(tmp_path, n=8)
    g = asrbench.groups(rows, k=4)
    assert [r["sample_id"] for r in g["short"]] == [f"test-{k:06d}" for k in range(4)]
    assert [r["sample_id"] for r in g["long"]] == [f"test-{k:06d}" for k in range(4, 8)]
    cfg = config.AsrServerConfig(name="fake_asr", port=8200, fake=config.FakeAsrTiming(base_ms=10, per_item_ms=5))
    eng = asr.FakeAsrEngine(cfg, tmp_path)
    eng.load()
    audio = {k: [asr.read_wav_bytes((tmp_path / r["audio_path"]).read_bytes()) for r in v] for k, v in g.items()}
    res = asrbench.bench(eng, audio, [1, 2, 4], repeats=3, log=lambda *_: None)
    pts = res["groups"]["short"]
    assert [p["batch_size"] for p in pts] == [1, 2, 4] and all(len(p["repeats"]) == 3 for p in pts)
    assert pts[0]["compute_ms"]["median"] == pytest.approx(15, abs=8)  # 10 + 5 x 1
    assert pts[2]["utt_per_s"]["median"] > pts[0]["utt_per_s"]["median"]  # batching amortises the base cost
    assert pts[0]["repeats"][0]["texts"] == ["Sentence 0."]
    with pytest.raises(ValueError):
        asrbench.bench(eng, audio, [1], repeats=2)
