"""Trace-replay capacity (P3-AC7c, SPEC §7.5, ARCH §3.6)."""

import json
import math
import subprocess

import pytest

from llmserve import cli, config
from llmserve.analysis import aggregate, metrics, replay
from llmserve.backends import fake
from llmserve.loadgen import client
from llmserve.workload import traces
from tests.test_loadgen import fake_server  # noqa: F401 (fixture)
from tests.test_runner import repo  # noqa: F401 (fixture)

MS = 1_000_000


# --- Lindley recursion: hand-computed fixture --------------------------------------------------------------

def test_lindley_hand_computed():
    # arrivals 0, 1, 1.5, 6 s; service S = 2, 2, 1, 1 s; first-token delay F = 0.5, 0.25, 0.25, 0.5 s
    arr, s, f = [0.0, 1.0, 1.5, 6.0], [2.0, 2.0, 1.0, 1.0], [0.5, 0.25, 0.25, 0.5]
    out = replay.lindley(arr, s, f)
    # i=0: start = max(0, -)          = 0;   finish 2;  TTFT = 0 + 0.5           = 0.5
    # i=1: start = max(1, 2)          = 2;   finish 4;  TTFT = (2 - 1) + 0.25    = 1.25
    # i=2: start = max(1.5, 4)        = 4;   finish 5;  TTFT = (4 - 1.5) + 0.25  = 2.75
    # i=3: start = max(6, 5)          = 6;   finish 7;  TTFT = 0 + 0.5           = 0.5   (queue drained)
    assert out["start"] == pytest.approx([0, 2, 4, 6])
    assert out["finish"] == pytest.approx([2, 4, 5, 7])
    assert out["ttft"] == pytest.approx([0.5, 1.25, 2.75, 0.5])


def test_lindley_state_dependent_calibration_hand_computed():
    """SPEC 7.5 step 2a (v1.3): only a request that starts on an idle server gets S x k_S and F + d_F; a request that
    starts at the previous finish keeps the back-to-back S and F. Same arrivals/inputs as the fixture above,
    k_S = 1.5, d_F = 0.1 s."""
    arr, s, f = [0.0, 1.0, 1.5, 6.0], [2.0, 2.0, 1.0, 1.0], [0.5, 0.25, 0.25, 0.5]
    out = replay.lindley(arr, s, f, k_s=1.5, d_f=0.1)
    # i=0: idle (nothing before) -> S 3.0, F 0.6: start 0, finish 3,   TTFT 0.6
    # i=1: 1 < 3, queued         -> S 2.0, F 0.25: start 3, finish 5,  TTFT (3 - 1) + 0.25 = 2.25
    # i=2: 1.5 < 5, queued       -> S 1.0, F 0.25: start 5, finish 6,  TTFT (5 - 1.5) + 0.25 = 3.75
    # i=3: 6 >= 6, idle (the server became free exactly at arrival: no wait, clocks counted as idle)
    #                            -> S 1.5, F 0.6:  start 6, finish 7.5, TTFT 0.6
    assert out["idle"] == [True, False, False, True]
    assert out["start"] == pytest.approx([0, 3, 5, 6])
    assert out["finish"] == pytest.approx([3, 5, 6, 7.5])
    assert out["ttft"] == pytest.approx([0.6, 2.25, 3.75, 0.6])
    plain = replay.lindley(arr, s, f)  # defaults k_S = 1, d_F = 0: the uncalibrated recursion
    assert plain["ttft"] == pytest.approx([0.5, 1.25, 2.75, 0.5])


def _rec(i, sid, send_ms, first_ms, last_ms, warm=False):
    return {"i": i, "sample_id": sid, "t_sched_ns": send_ms * MS, "t_send_ns": send_ms * MS,
            "t_first_ns": first_ms * MS, "t_last_ns": last_ms * MS, "chunk_times_ns": [first_ms * MS, last_ms * MS],
            "n_out": 2, "status": "ok", "warmup": warm}


def test_real_starts_and_calibration_factors_hand_computed():
    """Real start = max(t_send, t_last of the previous request); idle start iff start = t_send (SPEC 7.5 step 2a).
    k_S = median S_real/S and d_F = median F_real - F over measured idle starts, per run; then median over runs."""
    table = {"w": {"S": 1.0, "F": 0.1}, "s0": {"S": 2.0, "F": 0.10}, "s1": {"S": 2.0, "F": 0.15},
             "s2": {"S": 1.0, "F": 0.10}, "s3": {"S": 1.0, "F": 0.10}}
    run1 = [_rec(0, "w", -3000, -2900, -2000, warm=True),  # warm-up: queues like any request, never a factor
            _rec(1, "s0", 0, 150, 2150),       # idle: S_real 2.15 (x1.075), F_real 0.15 (+0.05)
            _rec(2, "s1", 1000, 2300, 4150),   # queued behind s0: start 2.15, S_real 2.0, F_real 0.15 (not used)
            _rec(3, "s2", 5000, 5130, 6130)]   # idle: S_real 1.13 (x1.13), F_real 0.13 (+0.03)
    st = replay.real_starts(run1)
    assert st["idle"] == [True, True, False, True]
    assert st["start"][2] == pytest.approx(2.15)  # seconds on the records' clock (t_ns / 1e9)
    assert st["S_real"][2] == pytest.approx(2.0) and st["F_real"][2] == pytest.approx(0.15)
    run2 = [_rec(0, "s3", 0, 160, 1200)]   # one idle start: x1.2, +0.06
    run3 = [_rec(0, "s3", 0, 120, 1000)]   # one idle start: x1.0, +0.02
    cal = replay.calibration_factors({"r1": run1, "r2": run2, "r3": run3}, table)
    r1 = cal["per_run"][0]
    assert r1["run_id"] == "r1" and r1["n_idle_measured"] == 2 and r1["n_queued_measured"] == 1
    assert r1["k_S"] == pytest.approx((1.075 + 1.13) / 2) and r1["d_F_s"] == pytest.approx(0.04)
    assert cal["k_S"] == pytest.approx(1.1025) and cal["d_F_s"] == pytest.approx(0.04)  # medians over the 3 runs
    assert cal["source_run_ids"] == ["r1", "r2", "r3"]


def test_overall_scale_and_variant_iv_inputs_hand_computed():
    """SPEC 7.5 (iv) (v1.5): k_all = median S_real/S over ALL measured requests of the (b) run (idle starts and queued
    ones), per run, then the median over runs. The variant scales every S by k_all and keeps only the step-2a F shift
    (d_F) for idle starts; k_S is not applied on top (the scale replaces it)."""
    table = {"w": {"S": 1.0, "F": 0.1}, "s0": {"S": 2.0, "F": 0.10}, "s1": {"S": 2.0, "F": 0.15},
             "s2": {"S": 1.0, "F": 0.10}}
    run = [_rec(0, "w", -3000, -2900, -2000, warm=True),  # warm-up: never counted
           _rec(1, "s0", 0, 150, 2200),       # idle, S_real 2.2 -> x1.10
           _rec(2, "s1", 1000, 2350, 4400),   # queued (starts at 2.2), S_real 2.2 -> x1.10... 4.4 - 2.2
           _rec(3, "s2", 5000, 5130, 6200)]   # idle, S_real 1.2 -> x1.20
    ov = replay.overall_scale({"b1": run}, table)
    assert ov["per_run"][0]["n_measured"] == 3 and ov["per_run"][0]["n_idle"] == 2
    assert ov["per_run"][0]["k_all"] == pytest.approx(1.10)  # median of (1.10, 1.10, 1.20)
    assert ov["k_all"] == pytest.approx(1.10) and ov["source_run_ids"] == ["b1"]
    scaled, cal_iv = replay.variant_iv_inputs(table, {"k_S": 1.03, "d_F_s": 0.035}, ov["k_all"])
    assert scaled["s0"]["S"] == pytest.approx(2.2) and scaled["s0"]["F"] == pytest.approx(0.10)
    assert table["s0"]["S"] == 2.0  # the input table is not modified
    assert cal_iv == {"k_S": 1.0, "d_F_s": 0.035}
    assert replay.variant_iv_inputs(table, None, 1.1)[1] == {"k_S": 1.0, "d_F_s": 0.0}


def test_variant_iv_capacity_drops_with_a_uniformly_slower_card():
    """A server 10 % slower everywhere has lower capacity: scaled inputs through search_capacity (the check that the
    variant moves the capacity, which (iii) alone cannot see)."""
    manifest = [{"sample_id": f"t{k}"} for k in range(60)]
    table = {r["sample_id"]: {"S": 2.0, "F": 0.1, "TPOT": 0.04} for r in manifest}
    slo = metrics.Slo("t", 3.0, 0.1)
    base = replay.search_capacity(table, manifest, "x", n=60, seed=1, slo=slo, start_rps=0.1, rel_tol=0.02)
    scaled, cal_iv = replay.variant_iv_inputs(table, None, 1.10)
    slow = replay.search_capacity(scaled, manifest, "x", n=60, seed=1, slo=slo, start_rps=0.1, rel_tol=0.02,
                                  cal=cal_iv)
    assert slow["capacity_rps"] < base["capacity_rps"]
    # utilisation at the knee is the same, but the TTFT bound is not scaled: waits grow with S, so the capacity falls
    # by MORE than 1/1.10 (the amplification P4 saw: a 6.5 % slower card moved the replayed P95 from 4.78 to 5.77 s)
    assert slow["capacity_rps"] < base["capacity_rps"] / 1.10
    assert slow["capacity_rps"] > base["capacity_rps"] / 1.40


def test_range_rel_includes_every_variant():
    assert replay.range_rel(1.0, [0.95, 1.08, None]) == pytest.approx(0.08)
    assert replay.range_rel(1.0, []) == 0.0 and replay.range_rel(0.0, [1.0]) is None


def test_structure_check_tolerance():
    # SPEC 7.5 step 3 (i): +-5 % of measured or +-0.05 s, whichever is larger
    assert replay.check_structure(0.5, 0.54)["passed"] and not replay.check_structure(0.5, 0.56)["passed"]
    assert replay.check_structure(2.0, 2.09)["passed"] and not replay.check_structure(2.0, 2.11)["passed"]


def test_outcome_rules():
    """SPEC 7.5 "Outcomes" (v1.3)."""
    ok_e2e = {"status": "done", "passed": True, "abs_error_s": 0.1, "predicted_ttft_p95_s": 0.8,
              "measured_ttft_p95_s": 0.9, "rel_error": -0.11}
    bad_e2e = {**ok_e2e, "passed": False, "predicted_ttft_p95_s": 0.6, "abs_error_s": 0.3, "rel_error": -0.333}
    o = replay.outcome(structure_passed=True, e2e_b=ok_e2e, range_rel=0.05)
    assert o["outcome"] == "validated" and o["label"] == "trace-replay (calibrated), validated" and o["reportable"]
    o = replay.outcome(structure_passed=True, e2e_b=bad_e2e, range_rel=0.08)
    assert o["outcome"] == "e2e_failed_capacity_agrees" and o["reportable"]
    assert o["label"].startswith("trace-replay (calibrated); end-to-end check failed by -0.300 s")
    o = replay.outcome(structure_passed=True, e2e_b=bad_e2e, range_rel=0.12)  # (iii) wider than +-10 %
    assert o["outcome"] == "fallback" and not o["reportable"] and "7.3" in o["label"]
    # SPEC 7.5 Outcomes, third bullet: "the (iii) range is wider than +-10 %" means the method does not hold, even
    # when (i) and (ii) pass (verifier P3 round-1 note 6)
    o = replay.outcome(structure_passed=True, e2e_b=ok_e2e, range_rel=0.12)
    assert o["outcome"] == "fallback" and not o["reportable"] and "range" in o["label"]
    o = replay.outcome(structure_passed=False, e2e_b=ok_e2e, range_rel=0.0)  # (i) MUST pass
    assert o["outcome"] == "fallback" and not o["reportable"]
    o = replay.outcome(structure_passed=None, e2e_b={"status": "pending"}, range_rel=None)
    assert o["outcome"] == "pending" and not o["reportable"] and "NOT validated" in o["label"]


def test_replay_trace_excludes_warmup_but_queues_it():
    # 21 requests: 20 warm-up (SPEC 7.1 rule for n=21: max(20, 3) = 20) + 1 measured. All arrive at t=0.001*i, each
    # S = 1 s, F = 0.1 s. The measured request (i=20) waits behind 20 warm-up jobs: start = 20 s.
    rows = [{"i": i, "t_offset_s": 0.001 * i, "sample_id": f"s{i}"} for i in range(21)]
    table = {f"s{i}": {"S": 1.0, "F": 0.1, "TPOT": 0.02} for i in range(21)}
    r = replay.replay_rows(rows, table, slo=metrics.TEXT_SLO)
    assert r["n_measured"] == 1
    assert r["ttft_p95_s"] == pytest.approx(20 - 0.020 + 0.1)
    assert r["tpot_p95_s"] == pytest.approx(0.02) and r["meets"] is False


def test_service_table_medians_and_ranges():
    def rec(sid, send, first, last, n, warm=False, status="ok"):
        return {"i": 0, "sample_id": sid, "t_send_ns": send * MS, "t_first_ns": first * MS, "t_last_ns": last * MS,
                "chunk_times_ns": [first * MS, last * MS], "n_out": n, "status": status, "warmup": warm}
    runs = [
        [rec("a", 0, 100, 1100, 11), rec("w", 0, 1, 2, 2, warm=True)],
        [rec("a", 0, 120, 1320, 11)],
        [rec("a", 0, 110, 1210, 11), rec("b", 0, 50, 50, 1)],
    ]
    t = replay.service_table(runs)
    assert set(t) == {"a", "b"}  # warm-up rows are not measured service times
    # S = E2E: 1.1, 1.32, 1.21 -> median 1.21; F: 0.1, 0.12, 0.11 -> 0.11; TPOT = (E2E - TTFT)/(n-1): 0.1, 0.12, 0.11
    assert t["a"]["S"] == pytest.approx(1.21) and t["a"]["F"] == pytest.approx(0.11)
    assert t["a"]["TPOT"] == pytest.approx(0.11) and t["a"]["S_range"] == pytest.approx([1.1, 1.32])
    assert t["a"]["n_repeats"] == 3 and t["b"]["n_repeats"] == 1 and t["b"]["TPOT"] is None


# --- search -------------------------------------------------------------------------------------------------

def test_arrivals_scale_exactly_with_rate():
    """Why bisection is exact: with a fixed seed, offsets at rate r are offsets at rate 1 divided by r, so waits are
    monotone in the rate."""
    man = [{"sample_id": f"s{i:03d}"} for i in range(50)]
    _, a = traces.make_trace(man, "ab" * 32, "text", 1.0, 50, 7)
    _, b = traces.make_trace(man, "ab" * 32, "text", 4.0, 50, 7)
    assert [r["sample_id"] for r in a] == [r["sample_id"] for r in b]
    assert [r["t_offset_s"] / 4 for r in a] == pytest.approx([r["t_offset_s"] for r in b], rel=1e-12)


def test_capacity_search_matches_md1_for_deterministic_service():
    """A table with S = 100 ms, F = 20 ms for every sample is the M/D/1 queue of tests/test_capacity.py. One long
    trace (n large) approximates the stationary queue; capacity within 10 % of the analytic 8.59 req/s."""
    n = 5000
    man = [{"sample_id": f"s{i:05d}"} for i in range(n)]
    table = {m["sample_id"]: {"S": 0.1, "F": 0.02, "TPOT": 0.005} for m in man}
    res = replay.search_capacity(table, man, "ab" * 32, n=n, seed=1, slo=metrics.TEXT_SLO, start_rps=1.0,
                                 rel_tol=0.02)
    lo, hi = res["bracket_rps"]
    assert hi / lo - 1 <= 0.02 + 1e-12
    assert res["capacity_rps"] == lo
    assert res["capacity_rps"] == pytest.approx(8.59, rel=0.10)
    # every evaluated point is recorded with its trace id; verdicts are monotone in the rate
    pts = sorted(res["points"], key=lambda p: p["rate_rps"])
    assert [p["meets"] for p in pts] == sorted([p["meets"] for p in pts], reverse=True)
    assert all(p["trace_id"].startswith("text-r") for p in pts)


def test_too_short_trace_is_an_error():
    man = [{"sample_id": f"s{i:03d}"} for i in range(30)]
    table = {m["sample_id"]: {"S": 0.01, "F": 0.005, "TPOT": 0.002} for m in man}  # 30 x 10 ms < 1 s
    with pytest.raises(ValueError, match="too short"):
        replay.search_capacity(table, man, "ab" * 32, n=30, seed=1, slo=metrics.TEXT_SLO, start_rps=1.0)


def test_capacity_zero_when_tpot_fails_at_any_rate():
    man = [{"sample_id": f"s{i:03d}"} for i in range(100)]
    table = {m["sample_id"]: {"S": 0.1, "F": 0.02, "TPOT": 0.2} for m in man}  # TPOT 200 ms > 100 ms
    res = replay.search_capacity(table, man, "ab" * 32, n=100, seed=1, slo=metrics.TEXT_SLO, start_rps=1.0)
    assert res["capacity_rps"] == 0.0 and "TPOT" in res["note"]


def test_validation_check_tolerance():
    # +-20 % of measured or +-0.2 s, whichever is larger
    assert replay.check(0.5, 0.65)["passed"]  # |diff| 0.15 <= 0.2 s
    assert not replay.check(0.5, 0.75)["passed"]  # 0.25 > max(0.1, 0.2)
    assert replay.check(2.0, 2.39)["passed"] and not replay.check(2.0, 2.41)["passed"]  # 20 % of 2 = 0.4
    assert replay.validation_rate(0.03187) == 0.031  # rounded down to the generator resolution (0.001 req/s)


# --- fake backend: deterministic per-sample length ----------------------------------------------------------

def test_fake_hash_length_is_deterministic_and_in_range():
    cfg = config.FakeBackendConfig(name="fake", port=9999, prefill_ms=1, per_token_ms=1, output_tokens=40,
                                   length_mode="hash", output_tokens_min=5)
    ks = [fake.output_len(cfg, [{"role": "user", "content": f"sentence {i}"}]) for i in range(200)]
    assert min(ks) >= 5 and max(ks) <= 40 and len(set(ks)) > 20
    assert ks == [fake.output_len(cfg, [{"role": "user", "content": f"sentence {i}"}]) for i in range(200)]
    with pytest.raises(ValueError):
        config.FakeBackendConfig(name="fake", port=9999, prefill_ms=1, per_token_ms=1, output_tokens=4,
                                 length_mode="hash", output_tokens_min=5)


# --- end to end: replayed vs real open-loop P95 TTFT on the fake backend (AC7c) ------------------------------

@pytest.mark.slow
def test_replay_predicts_real_open_loop_fake_run(fake_server):  # noqa: F811
    """P3-AC7c accuracy check, ~90 s (`pytest -m slow`). Fake sequential backend with variable output lengths
    (20..60 tokens, S = 10 + (k-1)*8 ms, mean ~ 0.32 s). Step 1: back-to-back service times. Step 2: replay the
    open-loop trace. Real run on the same trace: P95 TTFT within +-10 %. Load rho ~ 0.65, so queueing dominates TTFT
    (a test that only checked the first-token delay would prove nothing).

    Why S must be long here: SPEC 7.5 sets S = client-side E2E, which includes ~3.6-6.6 ms of request-in latency per
    request that a busy server overlaps with the job ahead (measured on the M1, docs/notes/P3-gpu-baseline.md). With
    S ~ 75 ms that inflates service time ~8 % and P95 TTFT ~18 %; with S ~ 0.32 s (and seconds on the T4) the bias is
    a few per cent."""
    base = fake_server(prefill_ms=10, per_token_ms=8, output_tokens=60, extra="length_mode: hash\n"
                                                                              "output_tokens_min: 20\n")
    url = base + "/v1/chat/completions"
    man = [{"sample_id": f"test-{k:06d}"} for k in range(265)]
    bodies = {m["sample_id"]: {"model": "fake", "messages": [{"role": "user", "content": m["sample_id"]}],
                               "max_tokens": 256, "temperature": 0, "stream": True} for m in man}
    _, rows = traces.make_trace(man, "ab" * 32, "text", 2.0, 100, 3)
    # step 1: service times (warm-up = 20 other samples, as a service-time run would)
    used = {r["sample_id"] for r in rows}
    warm = [m["sample_id"] for m in man if m["sample_id"] not in used][:20]
    b2b_rows = ([{"i": k, "sample_id": s, "warmup": True} for k, s in enumerate(warm)]
                + [{"i": 20 + r["i"], "sample_id": r["sample_id"], "warmup": False} for r in rows])
    recs = client.run_back_to_back(url, b2b_rows, bodies, timeout_s=30)
    recs, _ = client.finalize(recs, lambda s: len(s.split()))
    table = replay.service_table([recs])
    mean_s = sum(v["S"] for v in table.values()) / len(table)
    assert 0.28 < mean_s < 0.36
    # step 2a: idle-start factors from a separate low-load open-loop run (the (a) role). The fake backend has no
    # idle-clock effect, so they must come out ~1 and ~0 ms (P3-AC3c v1.3)
    _, low = traces.make_trace([{"sample_id": s} for s in sorted(used)], "cd" * 32, "text", 1.0, 40, 5)
    low_recs = client.run(url, low, bodies, n_total=len(low), timeout_s=60)
    low_recs, _ = client.finalize(low_recs, lambda s: len(s.split()))
    cal = replay.calibration_factors({"low": low_recs}, table)
    assert cal["per_run"][0]["n_idle_measured"] >= 5
    assert cal["k_S"] == pytest.approx(1.0, abs=0.05) and abs(cal["d_F_s"]) < 0.010
    # step 2: replay prediction on the open-loop trace, calibrated (state-dependent)
    pred = replay.replay_rows(rows, table, slo=metrics.TEXT_SLO, cal=cal)
    # real open-loop run on the same trace
    real = client.run(url, rows, bodies, n_total=len(rows), timeout_s=60)
    real, _ = client.finalize(real, lambda s: len(s.split()))
    meas = metrics.summarize(real, n_total=len(rows), slo=metrics.TEXT_SLO, run_id="r", exp_id="e")
    p95_real = meas["latency"]["ttft_s"]["p95"]
    assert meas["send_lag_ms"]["valid"]
    assert p95_real > 3 * pred["ttft_min_s"], "the trace must queue, or the test proves nothing"
    assert pred["ttft_p95_s"] == pytest.approx(p95_real, rel=0.10)


# --- llmserve replay end to end (config -> replay.json) -----------------------------------------------------

def test_replay_cli_writes_replay_json(repo, monkeypatch):  # noqa: F811
    """Synthetic service-time and low-load run dirs written by the real runner (fake backend), then
    `llmserve replay` -> results/<exp>/replay.json with ARCH 3.6's fields."""
    from llmserve.workload import fleurs

    dev = [{"sample_id": f"dev-{k:06d}", "fleurs_id": 3000 + k, "split": "dev", "en_text": f"Dev {k}.",
            "hi_ref": "देव", "audio_path": "a.wav", "audio_seconds": 1.0, "en_words": 2} for k in range(25)]
    fleurs.manifest_path(repo, "dev").write_bytes(fleurs.manifest_bytes(dev))
    # a 30-sample test manifest, so the service-time runs cover every sample any replay seed can draw (as the real
    # service-time runs cover all 265 test samples)
    rows = [{"sample_id": f"test-{k:06d}", "fleurs_id": k, "split": "test", "en_text": f"Sentence {k}.",
             "hi_ref": f"वाक्य {k}।", "audio_path": "a.wav", "audio_seconds": 1.0, "en_words": 2} for k in range(30)]
    mpath = fleurs.manifest_path(repo, "test")
    mpath.write_bytes(fleurs.manifest_bytes(rows))
    h, body = traces.make_trace(rows, fleurs.sha256_file(mpath), "text", 20.0, 30, 1)
    tpath = traces.write_trace(repo / "results" / "traces", h, body)
    e = repo / "configs" / "experiments" / "e.yaml"
    e.write_text("\n".join(f"  trace: {tpath.relative_to(repo)}" if ln.startswith("  trace:") else ln
                           for ln in e.read_text().splitlines()) + "\n")
    b = repo / "configs" / "backends" / "fake.yaml"  # S ~ 90 ms: a burst of 30 requests queues past 1 s
    b.write_text(b.read_text().replace("per_token_ms: 2", "per_token_ms: 20"))
    exps = repo / "configs" / "experiments"
    base = (exps / "e.yaml").read_text().split("sweep:")[0]
    (exps / "svc.yaml").write_text(base.replace("exp_id: it-fake", "exp_id: it-svc").replace(
        "loadgen:\n", "loadgen:\n  mode: back_to_back\n  warmup_split: dev\n  warmup_n: 20\n  warmup_seed: 1\n"))
    # (a) runs at low load (5 req/s, S ~ 90 ms): most requests start on an idle server, as the calibration needs
    hl, bl = traces.make_trace(rows, fleurs.sha256_file(mpath), "text", 5.0, 30, 2)
    tl = traces.write_trace(repo / "results" / "traces", hl, bl)
    (exps / "low.yaml").write_text(base.replace("exp_id: it-fake", "exp_id: it-low").replace(
        str(tpath.relative_to(repo)), str(tl.relative_to(repo))))
    (exps / "rep.yaml").write_text("""exp_id: it-replay
phase: 3
service_time_exp: it-svc
slo: text
search:
  n_requests: 30
  seed: 1
  start_rps: 1.0
  rel_tol: 0.02
spread:
  n_seeds: 20
  first_seed: 1
validation:
  a_exp: it-low
  b_exp: it-val
  b_n_requests: 30
  b_seed: 1
""")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"], cwd=repo, check=True)
    assert cli.main(["run", "--config", "configs/experiments/svc.yaml"]) == 0
    assert cli.main(["run", "--config", "configs/experiments/low.yaml"]) == 0
    assert cli.main(["replay", "--config", "configs/experiments/rep.yaml"]) == 0
    r = json.loads((repo / "results" / "it-replay" / "replay.json").read_text())
    assert r["method"] == "trace-replay" and r["git_dirty"] is False
    assert len(r["inputs"]["service_time_run_ids"]) >= 3 and len(r["inputs"]["per_sample"]) == 30
    row = r["inputs"]["per_sample"][0]
    assert {"sample_id", "S", "F", "TPOT", "S_range", "F_range", "TPOT_range"} <= set(row)
    assert r["per_rate"] and {"trace_id", "seed", "n", "ttft_p95_s", "tpot_p95_s", "meets"} <= set(r["per_rate"][0])
    cap = r["capacity"]
    assert cap["capacity_users"] == pytest.approx(10 * cap["capacity_rps"])
    assert cap["search_rel_tol"] == 0.02 and cap["spread"]["n_seeds"] == 20
    assert cap["spread"]["ttft_p95_p10_s"] <= cap["spread"]["ttft_p95_p90_s"]
    # v1.3 (SPEC 7.5 step 2a, ARCH 3.6): calibration from the (a) runs' idle starts
    cal = r["calibration"]
    assert cal["source_exp"] == "it-low" and cal["source_run_ids"] == r["validation"]["end_to_end"]["a"]["run_ids"]
    assert all(pr["n_idle_measured"] >= 1 for pr in cal["per_run"])
    assert math.isfinite(cal["k_S"]) and math.isfinite(cal["d_F_s"])
    unc = r["capacity_uncalibrated"]
    assert unc["capacity_users"] == pytest.approx(10 * unc["capacity_rps"])
    assert r["capacity_b_factors"] is None  # no (b) run yet
    # (i) structure check on every real run: own S_real/F_real replayed vs measured P95 (+-5 % or 0.05 s)
    st = r["validation"]["structure"]
    assert len(st["runs"]) >= 3 and st["status"] == "done"
    s0 = st["runs"][0]
    assert s0["tolerance_s"] == pytest.approx(max(0.05, 0.05 * s0["measured_ttft_p95_s"]))
    assert s0["passed"] and isinstance(st["passed"], bool)
    assert {"idle", "queued"} == set(s0["s_error"]) and "calibrated" in s0["s_error"]["idle"]
    # (ii) end to end: (a) reported as the calibration source; (b) pending with its plan
    va = r["validation"]["end_to_end"]["a"]
    assert va["status"] == "done" and len(va["run_ids"]) >= 3 and va["calibration_source"] is True
    assert va["tolerance_s"] == pytest.approx(max(0.2, 0.2 * va["measured_ttft_p95_s"]))
    assert isinstance(va["passed"], bool) and "predicted_uncalibrated_ttft_p95_s" in va
    vb = r["validation"]["end_to_end"]["b"]  # not run yet: the plan says which run to do
    assert vb["status"] == "pending" and vb["plan"]["rate_rps"] == replay.validation_rate(cap["capacity_rps"])
    assert "predicted_uncalibrated" in vb["plan"]
    assert (repo / "results" / "traces" / f"{vb['plan']['trace_id']}.jsonl").exists()
    assert r["outcome"] == "pending" and r["reportable"] is False and "NOT validated" in r["label"]
    assert math.isfinite(cap["capacity_rps"])

    # v1.4 (SPEC 7.5 Tiers, ARCH 3.6): the same inputs replayed at both tiers, each tier with its own (b) run;
    # inputs, calibration and the (i) structure check are shared; the low-load (a) runs serve as the strict (b) here.
    # This 30-request fake workload never queues past 5 s, so the relaxed bound is scaled to 2.0 s for the plumbing
    # check: looser than strict, still reachable by a 30-request burst (the real 5.0 s is tested in test_tiers.py).
    monkeypatch.setitem(metrics.RELAXED_SLOS, "text", metrics.Slo("text_relaxed", 2.0, 0.100))
    (exps / "rep2.yaml").write_text("""exp_id: it-replay-tiers
phase: 4
service_time_exp: it-svc
slo: text
search:
  n_requests: 30
  seed: 1
  start_rps: 1.0
  rel_tol: 0.02
validation:
  a_exp: it-low
tiers:
  strict:
    b_exp: it-low
    b_n_requests: 30
    b_seed: 1
  relaxed:
    b_exp: it-val-relaxed
    b_n_requests: 30
    b_seed: 1
""")
    assert cli.main(["replay", "--config", "configs/experiments/rep2.yaml"]) == 0
    t = json.loads((repo / "results" / "it-replay-tiers" / "replay.json").read_text())
    assert set(t["tiers"]) == {"strict", "relaxed"} and "capacity" not in t
    assert t["calibration"] == r["calibration"] and t["validation"]["structure"]["passed"] is not None
    st, rl = t["tiers"]["strict"], t["tiers"]["relaxed"]
    assert st["slo"]["ttft_p95_max_s"] == 1.0 and rl["slo"]["ttft_p95_max_s"] == 2.0
    assert st["capacity"]["capacity_rps"] == pytest.approx(cap["capacity_rps"])  # strict tier = the v1.3 result
    assert rl["capacity"]["capacity_rps"] > st["capacity"]["capacity_rps"]
    assert st["end_to_end"]["b"]["status"] == "done"  # its (b) exists
    assert rl["end_to_end"]["b"]["status"] == "pending" and rl["outcome"] == "pending"
    assert rl["end_to_end"]["b"]["plan"]["rate_rps"] == replay.validation_rate(rl["capacity"]["capacity_rps"])
    with pytest.raises(config.ConfigError):  # tiers and validation.b_* are exclusive
        (exps / "rep3.yaml").write_text((exps / "rep2.yaml").read_text().replace(
            "  a_exp: it-low\n", "  a_exp: it-low\n  b_exp: x\n"))
        config.load_replay(exps / "rep3.yaml")

    # v1.7 (P7-AC0a, ADR-014): new service-time runs on this session's card, replayed with the FIXED step-2a factors of
    # an earlier replay (P3's, as carried by P4's file); no new validation run. The uncalibrated replay is alongside,
    # and the source's per-tier (b)-factor and (iv) inputs are replayed as a labelled sensitivity.
    src = repo / "results" / "it-replay-tiers" / "replay.json"
    s = json.loads(src.read_text())
    s["calibration"] = {**s["calibration"], "k_S": 1.25, "d_F_s": 0.040}  # make the factors visible in the result
    s["tiers"]["relaxed"]["capacity_b_overall"] = {"capacity_rps": 0.0, "scale": {"k_all": 1.10, "d_F_s": 0.040}}
    src.write_text(json.dumps(s))
    (exps / "rep4.yaml").write_text("""exp_id: it-replay-fixed
phase: 7
service_time_exp: it-svc
slo: text
search:
  n_requests: 30
  seed: 1
  start_rps: 1.0
  rel_tol: 0.02
fixed_calibration:
  source_replay_exp: it-replay-tiers
  tiers: [strict, relaxed]
""")
    assert cli.main(["replay", "--config", "configs/experiments/rep4.yaml"]) == 0
    f = json.loads((repo / "results" / "it-replay-fixed" / "replay.json").read_text())
    assert f["calibration"]["k_S"] == 1.25 and f["calibration"]["d_F_s"] == 0.040
    assert f["calibration"]["fixed_from"] == "it-replay-tiers"
    assert f["validation"]["structure"]["status"] == "not applicable"
    table = replay.service_table([aggregate.load_requests(rd)
                                  for rd in replay._valid_runs(repo / "results" / "it-svc")])
    mpath = fleurs.manifest_path(repo, "test")
    manifest = fleurs.load_manifest(mpath)
    for tier in ("strict", "relaxed"):
        ft = f["tiers"][tier]
        assert ft["label"] == "trace-replay (calibrated; factors from P3 / P4 validation)"
        assert ft["outcome"] == "fixed-factors" and ft["reportable"] is True and ft["validated"] is False
        want = replay.search_capacity(table, manifest, fleurs.sha256_file(mpath), n=30, seed=1,
                                      slo=metrics.tier_slo("text", tier), start_rps=1.0, rel_tol=0.02,
                                      cal={"k_S": 1.25, "d_F_s": 0.040})
        assert ft["capacity"]["capacity_rps"] == pytest.approx(want["capacity_rps"])
        assert ft["capacity_uncalibrated"]["capacity_rps"] >= ft["capacity"]["capacity_rps"]
    assert f["tiers"]["strict"]["capacity_b_factors"]["factors"]["source"] == "it-replay-tiers"
    assert f["tiers"]["relaxed"]["capacity_b_factors"] is None  # the source's relaxed (b) is pending here
    assert f["tiers"]["relaxed"]["capacity_b_overall"]["scale"]["k_all"] == 1.10
    assert f["tiers"]["strict"]["capacity_b_overall"] is None
    with pytest.raises(config.ConfigError):  # fixed factors take no validation runs
        (exps / "rep5.yaml").write_text((exps / "rep4.yaml").read_text() + "validation:\n  a_exp: it-low\n")
        config.load_replay(exps / "rep5.yaml")
