"""P7 (P6 handover, verifier P6 note 9): the two GPU processes' profiler windows open at ONE wall-clock instant.

In P6 the ASR server armed its window 30 s after its own first call and vLLM 30 s after the load started, so the two
traces barely overlapped (0 / 135 / 39 ms). Now the runner drives both windows over HTTP from one thread: both
``/start_profile`` requests are sent at the same scheduled instant, and both ``/stop_profile`` requests at another."""

import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from llmserve import config
from llmserve.asr import server as asr
from llmserve.profiling import aligned
from tests.test_speech_run import speech_repo  # noqa: F401 (fixture)


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t
        self.lock = threading.Lock()

    def now(self):
        with self.lock:
            return self.t

    def sleep(self, s):
        with self.lock:
            self.t += max(0.0, s)


def test_aligned_window_sends_every_start_then_every_stop_at_the_scheduled_instants():
    clk = FakeClock()
    sent = []

    def post(url):
        sent.append((url, clk.now()))

    res = aligned.aligned_window({"llm": "http://a", "asr": "http://b"}, start_s=30.0, duration_s=3.0,
                                 t_load_start_unix=1000.0, post=post, now=clk.now, sleep=clk.sleep)
    starts = [t for u, t in sent if u.endswith("/start_profile")]
    stops = [t for u, t in sent if u.endswith("/stop_profile")]
    assert sorted(u for u, _ in sent) == ["http://a/start_profile", "http://a/stop_profile",
                                         "http://b/start_profile", "http://b/stop_profile"]
    assert starts == [1030.0, 1030.0] and stops == [1033.0, 1033.0]
    assert res["scheduled_open_unix"] == 1030.0 and res["scheduled_close_unix"] == 1033.0
    assert set(res["targets"]) == {"llm", "asr"}
    assert res["targets"]["llm"]["start_sent_unix"] == 1030.0 and res["targets"]["asr"]["error"] is None
    assert res["overlap_s"] == pytest.approx(3.0)


def test_aligned_window_reports_an_error_without_raising():
    clk = FakeClock()

    def post(url):
        if "b/start" in url:
            raise RuntimeError("down")

    res = aligned.aligned_window({"llm": "http://a", "asr": "http://b"}, start_s=1.0, duration_s=1.0,
                                 t_load_start_unix=1000.0, post=post, now=clk.now, sleep=clk.sleep)
    assert "down" in res["targets"]["asr"]["error"]
    assert res["targets"]["llm"]["error"] is None
    assert res["overlap_s"] is None  # one window never opened: no common window


def test_asr_server_remote_window_opens_and_closes_on_request(tmp_path):
    from tests.test_asr_gateway import _fake_repo

    rows = _fake_repo(tmp_path)
    cfg = config.AsrServerConfig(name="fake_asr", port=8200, fake=config.FakeAsrTiming(base_ms=5))
    prof = {"dir": str(tmp_path / "tr"), "mode": "remote"}
    with TestClient(asr.create_app(cfg, tmp_path, profile=prof)) as c:
        audio = (tmp_path / rows[2]["audio_path"]).read_bytes()
        t0 = time.time()
        assert c.post("/start_profile").status_code == 200
        for _ in range(3):
            assert c.post("/v1/audio/transcriptions", files={"file": ("x.wav", audio, "audio/wav")}).status_code == 200
        assert c.post("/stop_profile").status_code == 200
        w = c.get("/stats").json()["profile_window"]
    assert t0 <= w["opened_unix"] <= w["closed_unix"]
    assert w["steps"] == 3
    files = list((tmp_path / "tr").glob("asr*.json*"))
    assert len(files) == 1
    import gzip

    trace = json.loads(gzip.open(files[0]).read()) if files[0].suffix == ".gz" else json.loads(files[0].read_text())
    names = {e.get("name") for e in trace["traceEvents"]}
    assert {"ProfilerStep#0", "ProfilerStep#2"} <= names


def test_asr_server_without_remote_mode_has_no_profile_endpoints(tmp_path):
    from tests.test_asr_gateway import _fake_repo

    _fake_repo(tmp_path)
    cfg = config.AsrServerConfig(name="fake_asr", port=8200, fake=config.FakeAsrTiming(base_ms=5))
    with TestClient(asr.create_app(cfg, tmp_path)) as c:
        assert c.post("/start_profile").status_code == 404


def test_speech_run_profile_opens_the_asr_window_at_load_start_plus_start_s(speech_repo):  # noqa: F811
    from llmserve import runner

    p = speech_repo / "configs/experiments/s.yaml"
    p.write_text(p.read_text().replace("exp_id: it-speech\nrepeats: 3\n", "exp_id: it-speech-prof\nrepeats: 3\n")
                 + "profile:\n  start_s: 1.0\n  duration_s: 1.0\n")
    exp = config.load_experiment(p)
    rd, _ = runner.run_once(exp, repeat=0, log=lambda s: None)
    w = json.loads((rd / "profile_window.json").read_text())
    assert w["targets"]["asr"]["error"] is None
    assert w["scheduled_close_unix"] - w["scheduled_open_unix"] == pytest.approx(1.0)
    assert list((rd / "traces" / "asr").glob("asr*.json*"))
    meta = json.loads((rd / "meta.json").read_text())
    assert "aligned" in meta["notes"]

