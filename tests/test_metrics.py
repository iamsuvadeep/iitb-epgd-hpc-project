"""Metric maths (SPEC §5) against hand-computed fixtures.

Every expected number below is worked out by hand in the comments, so a reader can check the formula, not just
the code. Times are in nanoseconds on the client's monotonic clock (ARCH §4); 1 ms = 1_000_000 ns.
"""

import math

import pytest

from llmserve.analysis import metrics as m

MS = 1_000_000  # ns per ms


def rec(i, sched_ms, send_ms, chunks_ms, n_out, status="ok", warmup=False):
    """Request record (ARCH §3.5) with times given in ms for readability."""
    chunks = [int(c * MS) for c in chunks_ms]
    return {
        "i": i,
        "sample_id": f"test-{i:06d}",
        "t_sched_ns": int(sched_ms * MS),
        "t_send_ns": int(send_ms * MS),
        "t_first_ns": chunks[0] if chunks else None,
        "t_last_ns": chunks[-1] if chunks else None,
        "chunk_times_ns": chunks,
        "n_out": n_out,
        "status": status,
        "error": None if status == "ok" else "boom",
        "output_text": "x" if status == "ok" else None,
        "t_asr_ms": None,
        "warmup": warmup,
    }


# --- per-request metrics (SPEC §5.1) -----------------------------------------------------------------------

def test_ttft_e2e_tpot_itl_single_request():
    # send at 100 ms; chunks at 400, 450, 520, 600 ms; 5 output tokens.
    r = rec(0, 100, 100, [400, 450, 520, 600], n_out=5)
    assert m.ttft_s(r) == pytest.approx(0.300)  # 400 - 100
    assert m.e2e_s(r) == pytest.approx(0.500)  # 600 - 100
    # TPOT = (E2E - TTFT) / (n_out - 1) = (0.5 - 0.3) / 4 = 0.05
    assert m.tpot_s(r) == pytest.approx(0.050)
    # ITL = successive chunk gaps: 50, 70, 80 ms
    assert m.itl_s(r) == pytest.approx([0.050, 0.070, 0.080])
    # send lag = send - sched = 0
    assert m.send_lag_ms(r) == pytest.approx(0.0)


def test_tpot_undefined_for_single_token_and_errors():
    one = rec(0, 0, 0, [200], n_out=1)
    assert m.tpot_s(one) is None
    assert m.itl_s(one) == []
    err = rec(1, 0, 0, [], n_out=None, status="error")
    assert m.ttft_s(err) is None and m.e2e_s(err) is None and m.tpot_s(err) is None


def test_send_lag():
    r = rec(0, 1000, 1003.5, [1100, 1200], n_out=2)
    assert m.send_lag_ms(r) == pytest.approx(3.5)


# --- percentiles ---------------------------------------------------------------------------------------------

def test_percentile_linear_interpolation():
    # Linear interpolation between closest ranks (numpy default, "type 7"):
    # values 10,20,30,40; position = q * (n-1).
    v = [40, 10, 30, 20]
    assert m.percentile(v, 50) == pytest.approx(25.0)  # pos 1.5 -> 20 + 0.5*10
    assert m.percentile(v, 90) == pytest.approx(37.0)  # pos 2.7 -> 30 + 0.7*10
    assert m.percentile(v, 95) == pytest.approx(38.5)  # pos 2.85
    assert m.percentile(v, 99) == pytest.approx(39.7)  # pos 2.97
    assert m.percentile(v, 0) == 10 and m.percentile(v, 100) == 40
    assert m.percentile([7], 95) == 7
    assert m.percentile([], 50) is None


def test_percentile_summary():
    s = m.percentile_summary([1, 2, 3, 4, 5])
    # p90 pos 3.6 -> 4.6; p95 pos 3.8 -> 4.8; p99 pos 3.96 -> 4.96
    assert s == pytest.approx({"n": 5, "mean": 3.0, "p50": 3.0, "p90": 4.6, "p95": 4.8, "p99": 4.96})
    assert m.percentile_summary([]) == {"n": 0, "mean": None, "p50": None, "p90": None, "p95": None,
                                        "p99": None}


# --- warm-up exclusion (SPEC §7.1) ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "n_total, expected",
    [(10, 10), (20, 20), (50, 20), (200, 20), (201, 21), (300, 30), (1000, 100), (2001, 201)],
)
def test_warmup_count(n_total, expected):
    # first 20 requests or 10 % of the trace, whichever is larger (10 % rounded up); never more than the trace.
    assert m.warmup_count(n_total) == expected


def test_mark_warmup_uses_trace_index_not_completion_order():
    # Records arrive out of order (completion order); warm-up is decided by trace index i.
    recs = [rec(i, i, i, [i + 1, i + 2], 2) for i in reversed(range(25))]
    marked = m.mark_warmup(recs, n_total=25)
    assert sorted(r["i"] for r in marked if r["warmup"]) == list(range(20))
    assert sorted(r["i"] for r in marked if not r["warmup"]) == list(range(20, 25))
    assert all("warmup" in r for r in recs) and recs[0]["warmup"] is False  # inputs not mutated


# --- SLO, goodput, run summary -------------------------------------------------------------------------------

def test_slo_constants_match_spec():
    assert (m.TEXT_SLO.ttft_p95_max_s, m.TEXT_SLO.tpot_p95_max_s) == (1.0, 0.100)
    assert (m.SPEECH_SLO.ttft_p95_max_s, m.SPEECH_SLO.tpot_p95_max_s) == (1.5, 0.100)
    assert m.TEXT_SLO.min_success_rate == m.SPEECH_SLO.min_success_rate == 0.99


def test_request_meets_slo():
    slo = m.TEXT_SLO
    assert m.request_meets_slo(rec(0, 0, 0, [900, 1900], 11), slo)  # TTFT 0.9, TPOT 0.1 (boundary)
    assert not m.request_meets_slo(rec(0, 0, 0, [1100, 1200], 2), slo)  # TTFT 1.1
    assert not m.request_meets_slo(rec(0, 0, 0, [500, 1000], 3), slo)  # TPOT 0.25
    assert m.request_meets_slo(rec(0, 0, 0, [500], 1), slo)  # n_out=1: judged on TTFT only
    assert not m.request_meets_slo(rec(0, 0, 0, [], None, "error"), slo)


def _fixture_run():
    """22 warm-up requests ignored + 4 measured ones with hand-checkable numbers.

    With n_total = 26, warm-up = max(20, ceil(2.6)) = 20, so i = 0..19 are warm-up and i = 20..25 measured.
    Warm-up records get absurd latencies so any leak into the aggregates is obvious.
    """
    recs = [rec(i, 0, 0, [99_000, 199_000], 2) for i in range(20)]
    # measured (i, sched, send, chunks, n_out)
    recs += [
        rec(20, 10_000, 10_000, [10_200, 10_300, 10_400], 3),  # ttft .2  e2e .4  tpot .1   meets
        rec(21, 11_000, 11_002, [11_502, 11_602], 2),  # ttft .5  e2e .6  tpot .1   meets; lag 2 ms
        rec(22, 12_000, 12_000, [13_500, 13_550, 13_600], 3),  # ttft 1.5 e2e 1.6 tpot .05 TTFT miss
        rec(23, 13_000, 13_000, [13_100, 13_500], 2),  # ttft .1  e2e .5  tpot .4   TPOT miss
        rec(24, 14_000, 14_000, [14_300], 1),  # ttft .3  e2e .3  tpot -    meets (TTFT only)
        rec(25, 15_000, 15_001, [], None, "error"),  # error; lag 1 ms
    ]
    return recs


def test_summarize_hand_computed():
    recs = _fixture_run()
    s = m.summarize(recs, n_total=26, slo=m.TEXT_SLO, run_id="r", exp_id="e")
    assert s["n_requests_total"] == 26
    assert s["n_warmup_excluded"] == 20
    assert s["n_measured"] == 6
    assert s["n_ok"] == 5
    assert s["success_rate"] == pytest.approx(5 / 6)
    # window: first measured send (10.000 s) -> last measured t_last (14.300 s) = 4.3 s
    assert s["window_s"] == pytest.approx(4.3)
    assert s["achieved_rps"] == pytest.approx(5 / 4.3)
    # output tokens of ok measured requests: 3+2+3+2+1 = 11
    assert s["output_tokens_per_s"] == pytest.approx(11 / 4.3)
    # TTFT values (s): .2 .5 1.5 .1 .3 -> sorted .1 .2 .3 .5 1.5; p50 = .3; p95 pos 3.8 -> .5 + .8*1.0 = 1.3
    assert s["latency"]["ttft_s"]["p50"] == pytest.approx(0.3)
    assert s["latency"]["ttft_s"]["p95"] == pytest.approx(1.3)
    # TPOT values: .1 .1 .05 .4 (n_out=1 excluded) -> sorted .05 .1 .1 .4; p95 pos 2.85 -> .1 + .85*.3 = .355
    assert s["latency"]["tpot_s"]["n"] == 4
    assert s["latency"]["tpot_s"]["p95"] == pytest.approx(0.355)
    # E2E values: .4 .6 1.6 .5 .3 -> p50 .5
    assert s["latency"]["e2e_s"]["p50"] == pytest.approx(0.5)
    # ITL gaps (s): .1 .1 | .1 | .05 .05 | .4 -> 6 gaps, sorted .05 .05 .1 .1 .1 .4; p50 pos 2.5 -> .1
    assert s["latency"]["itl_s"]["n"] == 6
    assert s["latency"]["itl_s"]["p50"] == pytest.approx(0.1)
    # goodput: requests 20, 21, 24 meet the SLO -> 3 / 4.3 s
    assert s["goodput_rps"] == pytest.approx(3 / 4.3)
    # SLO verdict: success rate 0.833 < 0.99 and P95 TTFT 1.3 > 1.0 -> fails
    assert s["slo"]["meets"] is False
    assert s["slo"]["ttft_p95_s"] == pytest.approx(1.3)
    # send lag over ALL 26 records (client health includes warm-up): 24 zeros, 2 ms, 1 ms
    assert s["send_lag_ms"]["max"] == pytest.approx(2.0)
    assert s["send_lag_ms"]["p50"] == pytest.approx(0.0)
    # p99 pos 0.99*25 = 24.75 over sorted [0]*24 + [1, 2] -> 1 + .75*1 = 1.75
    assert s["send_lag_ms"]["p99"] == pytest.approx(1.75)
    assert s["send_lag_ms"]["valid"] is True


def test_slo_verdict_passes_and_fails_on_each_condition():
    good = {"success_rate": 1.0, "ttft_p95_s": 0.9, "tpot_p95_s": 0.09}
    assert m.slo_verdict(m.TEXT_SLO, **good) is True
    assert m.slo_verdict(m.TEXT_SLO, **{**good, "success_rate": 0.98}) is False
    assert m.slo_verdict(m.TEXT_SLO, **{**good, "ttft_p95_s": 1.01}) is False
    assert m.slo_verdict(m.TEXT_SLO, **{**good, "tpot_p95_s": 0.101}) is False
    assert m.slo_verdict(m.SPEECH_SLO, **{**good, "ttft_p95_s": 1.4}) is True
    # boundaries are inclusive (<=)
    assert m.slo_verdict(m.TEXT_SLO, success_rate=0.99, ttft_p95_s=1.0, tpot_p95_s=0.1) is True
    # missing data never passes
    assert m.slo_verdict(m.TEXT_SLO, success_rate=1.0, ttft_p95_s=None, tpot_p95_s=0.05) is False
    assert m.slo_verdict(m.TEXT_SLO, success_rate=1.0, ttft_p95_s=0.5, tpot_p95_s=None) is False


def test_send_lag_invalid_run_flagged():
    recs = [rec(i, i * 100, i * 100 + (20 if i == 99 else 0), [i * 100 + 50, i * 100 + 60], 2)
            for i in range(100)]
    s = m.summarize(recs, n_total=100, slo=m.TEXT_SLO, run_id="r", exp_id="e")
    # one 20 ms lag among 100: p99 pos 98.01 -> 0 + .01*20 = 0.2 ms; max 20 -> still valid (rule is on P99)
    assert s["send_lag_ms"]["p99"] == pytest.approx(0.2)
    assert s["send_lag_ms"]["valid"] is True
    recs2 = [rec(i, i * 100, i * 100 + (20 if i >= 98 else 0), [i * 100 + 50, i * 100 + 60], 2)
             for i in range(100)]
    s2 = m.summarize(recs2, n_total=100, slo=m.TEXT_SLO, run_id="r", exp_id="e")
    # two 20 ms lags: p99 pos 98.01 -> 20 -> > 10 ms -> invalid run
    assert s2["send_lag_ms"]["p99"] == pytest.approx(20.0)
    assert s2["send_lag_ms"]["valid"] is False


def test_summary_is_schema_valid():
    from llmserve import schema

    s = m.summarize(_fixture_run(), n_total=26, slo=m.TEXT_SLO, run_id="r", exp_id="e")
    schema.validate_summary(s)
    assert not math.isnan(s["window_s"])
