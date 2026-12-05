"""v1.2 output-length plumbing (P3-AC7a, SPEC §5.1/§5.2/§5.4, ARCH §3.5): finish_reason, output_len, cap_hit."""

import json
from pathlib import Path

import pytest

from llmserve import schema
from llmserve.analysis import aggregate
from llmserve.analysis import metrics as m

REPO = Path(__file__).resolve().parents[1]
MS = 1_000_000


def rec(i, n_out, finish="stop", status="ok", warmup=False):
    # send at i*1000 ms, first chunk 100 ms later, one chunk per token 10 ms apart
    t0 = i * 1000 * MS
    chunks = [t0 + 100 * MS + k * 10 * MS for k in range(max(n_out, 1))] if status == "ok" else []
    r = {"i": i, "sample_id": f"test-{i:06d}", "t_sched_ns": t0, "t_send_ns": t0,
         "t_first_ns": chunks[0] if chunks else None, "t_last_ns": chunks[-1] if chunks else None,
         "chunk_times_ns": chunks, "n_out": n_out if status == "ok" else None, "status": status,
         "error": None if status == "ok" else "boom", "output_text": "x" if status == "ok" else None,
         "t_asr_ms": None, "warmup": warmup}
    if finish != "absent":
        r["finish_reason"] = finish if status == "ok" else None
    return r


def summ(records, n_total=None, **kw):
    return m.summarize(records, n_total=n_total or len(records), slo=m.TEXT_SLO, run_id="r", exp_id="e", **kw)


def test_output_len_and_cap_hit_by_finish_reason():
    # 20 warm-up requests (ignored) + 5 measured: n_out 10, 20, 30, 256, 256; two hit the cap ("length").
    warm = [rec(i, 999 if i % 2 else 3, "length") for i in range(20)]
    measured = [rec(20, 10), rec(21, 20), rec(22, 30), rec(23, 256, "length"), rec(24, 256, "length")]
    s = summ(warm + measured)
    # mean = (10 + 20 + 30 + 256 + 256) / 5 = 572 / 5 = 114.4; p50 = 30 (middle value)
    # p95 (linear): rank 0.95 * 4 = 3.8 -> 256 + 0.8 * (256 - 256) = 256
    assert s["output_len"] == {"n": 5, "mean": pytest.approx(114.4), "p50": 30.0, "p95": 256.0}
    # 2 of 5 measured successful requests finished with "length"
    assert s["cap_hit"] == {"rate": pytest.approx(0.4), "n": 5, "rule": "finish_reason", "max_new_tokens": 256}
    schema.validate_summary(s)


def test_cap_hit_falls_back_to_n_out_rule_when_any_finish_reason_is_missing():
    # one record without finish_reason -> the whole run uses the n_out >= max_new_tokens rule (SPEC §5.2)
    rs = [rec(i, 5, "stop", warmup=True) for i in range(20)]
    rs += [rec(20, 256, "stop"), rec(21, 300, None), rec(22, 255, "length")]
    s = summ(rs)
    # n_out rule: 256 >= 256 yes, 300 yes, 255 no -> 2/3
    assert s["cap_hit"]["rule"] == "n_out"
    assert s["cap_hit"]["rate"] == pytest.approx(2 / 3)


def test_failed_requests_do_not_count():
    rs = [rec(i, 5, warmup=True) for i in range(20)] + [rec(20, 40), rec(21, 0, status="error")]
    s = summ(rs)
    assert s["output_len"]["n"] == 1 and s["output_len"]["mean"] == 40
    assert s["cap_hit"]["rate"] == 0.0


def test_no_successful_requests_gives_nulls():
    s = summ([rec(i, 5, warmup=True) for i in range(20)] + [rec(20, 0, status="error")])
    assert s["output_len"] == {"n": 0, "mean": None, "p50": None, "p95": None}
    assert s["cap_hit"]["rate"] is None
    schema.validate_summary(s)


def test_explicit_warmup_count_overrides_spec_rule():
    # back_to_back service-time runs (SPEC §7.5): exactly 20 warm-up, not 10 % of the trace
    rs = [rec(i, 5) for i in range(40)]
    assert summ(rs)["n_warmup_excluded"] == 20  # max(20, ceil(4)) = 20
    rs = [rec(i, 5) for i in range(285)]
    assert summ(rs)["n_warmup_excluded"] == 29  # SPEC 7.1 rule: ceil(28.5) = 29
    assert summ(rs, n_warmup=20)["n_warmup_excluded"] == 20


@pytest.mark.parametrize("value", ["stop", "length", None])
def test_record_accepts_finish_reason(value):
    r = rec(0, 3)
    r["finish_reason"] = value
    schema.validate_request(r)


def test_record_rejects_unknown_finish_reason():
    r = rec(0, 3)
    r["finish_reason"] = "banana"
    with pytest.raises(schema.ValidationError):
        schema.validate_request(r)


def test_pre_v12_records_and_summaries_still_validate():
    r = rec(0, 3, finish="absent")
    assert "finish_reason" not in r
    schema.validate_request(r)
    s = summ([rec(i, 3) for i in range(25)])
    del s["output_len"], s["cap_hit"]
    schema.validate_summary(s)


def test_every_committed_run_dir_still_validates():
    dirs = [p.parent for p in (REPO / "results").glob("*/*/meta.json")]
    assert dirs, "no committed run directories found"
    kinds = {schema.validate_any_run_dir(d)[0] for d in dirs}
    assert "load" in kinds


def test_analyze_checks_output_len_and_cap_hit(tmp_path):
    src = REPO / "tests" / "fixtures" / "run_valid"
    run = tmp_path / "run"
    run.mkdir()
    meta = json.loads((src / "meta.json").read_text())
    recs = [rec(i, 5 + i) for i in range(25)]
    s = m.summarize(recs, n_total=25, slo=m.TEXT_SLO, run_id=meta["run_id"], exp_id=meta["exp_id"])
    (run / "meta.json").write_text(json.dumps(meta))
    (run / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (run / "summary.json").write_text(json.dumps(s))
    assert aggregate.analyze_run(run)["consistent"]
    s["cap_hit"]["rate"] = 0.5  # a tampered value is caught
    (run / "summary.json").write_text(json.dumps(s))
    a = aggregate.analyze_run(run)
    assert not a["consistent"] and "cap_hit_rate" in a["diffs"]
