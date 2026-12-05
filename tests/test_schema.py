"""schema.py accepts valid result files and rejects invalid ones (P1-AC6)."""

import copy
import json
import shutil
from pathlib import Path

import pytest

from llmserve import schema
from llmserve.analysis import metrics

FIX = Path(__file__).parent / "fixtures" / "run_valid"


def load_meta():
    return json.loads((FIX / "meta.json").read_text())


def load_requests():
    return [json.loads(line) for line in (FIX / "requests.jsonl").read_text().splitlines() if line.strip()]


def make_summary():
    return metrics.summarize(load_requests(), n_total=2, slo=metrics.TEXT_SLO, run_id="20261110T093000-294e4ce",
                             exp_id="p1-fake-example")


def mutate(d, path, value):
    """Copy of d with d[path...] = value; value=DELETE removes the key."""
    out = copy.deepcopy(d)
    cur = out
    for k in path[:-1]:
        cur = cur[k]
    if value is DELETE:
        del cur[path[-1]]
    else:
        cur[path[-1]] = value
    return out


DELETE = object()


# --- valid fixtures pass -------------------------------------------------------------------------------------

def test_valid_fixtures_pass():
    schema.validate_meta(load_meta())
    for r in load_requests():
        schema.validate_request(r)
    schema.validate_summary(make_summary())


def test_validate_run_dir(tmp_path):
    run = tmp_path / "run"
    shutil.copytree(FIX, run)
    (run / "summary.json").write_text(json.dumps(make_summary()))
    assert schema.validate_run_dir(run) == {"requests": 2}


def test_validate_run_dir_cross_checks(tmp_path):
    run = tmp_path / "run"
    shutil.copytree(FIX, run)
    meta = json.loads((run / "meta.json").read_text())
    meta["config"] = {"telemetry": {"enabled": True}, "backend": {"name": "fake"}}
    (run / "meta.json").write_text(json.dumps(meta))
    s = make_summary()
    (run / "summary.json").write_text(json.dumps(s))
    with pytest.raises(ValueError, match="telemetry enabled"):
        schema.validate_run_dir(run)
    s["gpu"] = {"source": "mac", "n_samples": 3}
    (run / "gpu.csv").write_text("t_ns\n")
    (run / "summary.json").write_text(json.dumps(s))
    with pytest.raises(ValueError, match="summary.backend"):
        schema.validate_run_dir(run)
    s["backend"] = {"queue_len": 0}
    (run / "summary.json").write_text(json.dumps(s))
    assert schema.validate_run_dir(run) == {"requests": 2}
    (run / "summary.json").write_text(json.dumps({**s, "run_id": "20261110T093000-1111111"}))
    with pytest.raises(ValueError, match="run_id"):
        schema.validate_run_dir(run)


def test_validate_run_dir_reports_bad_line(tmp_path):
    run = tmp_path / "run"
    shutil.copytree(FIX, run)
    (run / "summary.json").write_text(json.dumps(make_summary()))
    with open(run / "requests.jsonl", "a") as f:
        f.write(json.dumps({"i": 2}) + "\n")
    with pytest.raises(ValueError, match="line 3"):
        schema.validate_run_dir(run)


def test_json_schema_export():
    s = schema.json_schemas()
    assert {"meta.json", "summary.json"} <= set(s)
    assert s["meta.json"]["additionalProperties"] is False
    json.dumps(s)  # serialisable


# --- invalid fixtures are rejected ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "path, value, why",
    [
        (["git_commit"], DELETE, "missing required field"),
        (["surprise"], 1, "unknown key"),
        (["platform"], "colab", "platform not in mac|kaggle|other"),
        (["run_id"], "run-1", "run_id format"),
        (["git_dirty"], "maybe", "wrong type"),
        (["versions"], {"python": "3.11.1"}, "torch version missing"),
        (["versions"], {"python": "3.11.1", "torch": "2.5.1", "llmserve": "0.1.0"}, "transformers missing"),
        (["backend_state"], DELETE, "fresh-state method missing (spec v1.1)"),
        (["backend_state", "method"], "none", "unknown fresh-state method"),
        (["models"], [], "no model recorded"),
        (["hardware", "gpu_count"], -1, "negative count"),
        (["hardware", "extra"], "x", "unknown nested key"),
        (["end_utc"], "2026-11-10T09:00:00Z", "end before start"),
        (["trace_id"], DELETE, "trace id missing"),
        (["seed"], DELETE, "seed missing"),
    ],
)
def test_invalid_meta_rejected(path, value, why):
    with pytest.raises(schema.ValidationError):
        schema.validate_meta(mutate(load_meta(), path, value))


@pytest.mark.parametrize(
    "path, value, why",
    [
        (["status"], "done", "unknown status"),
        (["n_out"], None, "ok without n_out"),
        (["t_last_ns"], None, "ok without t_last"),
        (["error"], "x", "ok with error"),
        (["t_first_ns"], 1000, "t_first before t_send"),
        (["chunk_times_ns"], [500001500, 300001500], "chunks out of order"),
        (["chunk_times_ns"], [300001600, 400001500, 500001500], "t_first != first chunk"),
        (["warmup"], DELETE, "missing warmup flag"),
        (["n_out"], -3, "negative n_out"),
        (["latency_ms"], 5, "unknown key"),
        (["n_out"], 0, "ok with empty completion"),
        (["t_first_ns"], None, "ok without t_first"),
    ],
)
def test_invalid_request_rejected(path, value, why):
    good = load_requests()[0]
    with pytest.raises(schema.ValidationError):
        schema.validate_request(mutate(good, path, value))


def test_error_record_needs_message():
    bad = load_requests()[1]
    bad["error"] = None
    with pytest.raises(schema.ValidationError):
        schema.validate_request(bad)


@pytest.mark.parametrize(
    "path, value, why",
    [
        (["slo"], DELETE, "no SLO verdict"),
        (["send_lag_ms", "valid"], DELETE, "no send-lag validity"),
        (["n_warmup_excluded"], DELETE, "warm-up count missing"),
        (["success_rate"], 1.5, "rate > 1"),
        (["n_ok"], 99, "n_ok > n_measured"),
        (["n_measured"], 5, "warm-up + measured != records"),
        (["latency", "ttft_s", "p95"], "fast", "wrong type"),
        (["slo", "name"], "audio", "unknown SLO"),
        (["throughput"], 1.0, "unknown key"),
    ],
)
def test_invalid_summary_rejected(path, value, why):
    with pytest.raises(schema.ValidationError):
        schema.validate_summary(mutate(make_summary(), path, value))


def test_trace_models():
    h = {"trace_id": "t", "mode": "text", "rate_rps": 0.5, "n_requests": 3, "seed": 1,
         "manifest_sha256": "a" * 64, "created": "2026-11-10T09:30:00Z"}
    schema.TraceHeader.model_validate(h)
    with pytest.raises(schema.ValidationError):
        schema.TraceHeader.model_validate({**h, "mode": "video"})
    with pytest.raises(schema.ValidationError):
        schema.TraceHeader.model_validate({**h, "rate_rps": 0})
    schema.TraceRow.model_validate({"i": 0, "t_offset_s": 0.01, "sample_id": "test-000001"})
    with pytest.raises(schema.ValidationError):
        schema.TraceRow.model_validate({"i": 0, "t_offset_s": -1, "sample_id": "test-000001"})


def test_empty_completion_is_recorded_as_error():
    empty = {**load_requests()[0], "status": "error", "error": "empty completion", "n_out": 0,
             "t_first_ns": None, "chunk_times_ns": [], "output_text": ""}
    schema.validate_request(empty)
    s = metrics.summarize([{**empty, "i": i} for i in range(21)], n_total=21, slo=metrics.TEXT_SLO,
                          run_id="r", exp_id="e")
    assert s["n_measured"] == 1 and s["success_rate"] == 0.0  # it counts against success
