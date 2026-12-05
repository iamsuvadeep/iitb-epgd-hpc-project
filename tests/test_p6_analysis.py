"""P6 analysis (v1.7): speech runs in their own figures, card + busy clock on every capacity row, F8 by measured load
level, the ASR overlap split (co-location interference) and GPU busy time per process from two traces (H7)."""

import json

import pytest

from llmserve.analysis import figures, speech
from llmserve.profiling import trace_analysis as ta
from tests.test_analysis import make_run
from tests.test_figures_p5 import CARD_A, CARD_B, FP16, VLLM, vllm_run

WHISPER = {"id": "openai/whisper-large-v3-turbo", "revision": "w", "role": "asr"}
SPEECH_MODELS = FP16 + [WHISPER]


def _set_clock(rd, mhz):
    s = json.loads((rd / "summary.json").read_text())
    s["gpu"] = {"sm_clock_mean_mhz": mhz}
    (rd / "summary.json").write_text(json.dumps(s))


def _speech_meta(rd, batching):
    meta = json.loads((rd / "meta.json").read_text())
    meta["config"]["slo"] = "speech"
    meta["config"]["speech"] = {"asr_config": {"batching": batching}}
    (rd / "meta.json").write_text(json.dumps(meta))


def _sweep(res, exp, rate, users, bracket_users, run_ids, file="sweep.json", tier="strict", window_s=60.0):
    (res / exp / file).write_text(json.dumps({
        "tier": tier, "censored": False, "capacity_rps": rate, "capacity_users": users,
        "bracket_rps": [None if u is None else u / 10 for u in bracket_users], "bracket_users": bracket_users,
        "sweep": {"window_s": window_s}, "note": None,
        "points": [] if rate is None else [{"rate_rps": rate, "run_ids": run_ids}]}))


# --- grouping and labels ---------------------------------------------------------------------------------------------

def test_group_model_puts_speech_runs_in_their_own_group():
    assert figures.group_model(FP16) == "meta-llama/Llama-3.2-3B-Instruct"
    g = figures.group_model(SPEECH_MODELS)
    assert g == "meta-llama/Llama-3.2-3B-Instruct + openai/whisper-large-v3-turbo (speech)"


def test_config_label_names_gpu_memory_utilization_only_when_not_the_default():
    assert figures.config_label({**VLLM, "gpu_memory_utilization": 0.9}) == "vllm FP16 (prefix cache on)"
    assert figures.config_label({**VLLM}) == "vllm FP16 (prefix cache on)"  # P5 configs without the field
    assert figures.config_label({**VLLM, "gpu_memory_utilization": 0.7}) == "vllm FP16 (prefix cache on, gmu 0.7)"


def test_run_config_label_adds_the_asr_batching_policy():
    cfg = {"backend": VLLM, "speech": {"asr_config": {"batching": {"kind": "none"}}}}
    assert figures.run_config_label(cfg) == "vllm FP16 (prefix cache on) + ASR batch 1"
    cfg["speech"]["asr_config"]["batching"] = {"kind": "dynamic", "max_batch": 8, "max_wait_ms": 50}
    assert figures.run_config_label(cfg) == "vllm FP16 (prefix cache on) + ASR dynamic(8, 50 ms)"
    assert figures.run_config_label({"backend": VLLM}) == "vllm FP16 (prefix cache on)"


# --- busy clock and F3 rows ------------------------------------------------------------------------------------------

def test_busy_clock_is_the_median_over_the_capacity_point_runs(tmp_path):
    res = tmp_path / "results"
    ids = [f"20261112T00000{k}-abcdef1" for k in range(4)]
    for rid, mhz in zip(ids, (560.0, 540.0, 600.0, 999.0), strict=True):
        _set_clock(vllm_run(res, "rc", rid, 9.0), mhz)
    _sweep(res, "rc", 9.0, 90.0, [90.0, 101.2], ids[:3])
    assert figures.sweep_busy_clock(res, "rc") == 560.0  # the 4th run is not at the capacity point
    _sweep(res, "rc", None, None, [None, 25.0], [])
    assert figures.sweep_busy_clock(res, "rc") is None


def test_f3_rows_name_card_and_clock_and_label_the_p5_protocol(tmp_path):
    res = tmp_path / "results"
    rd = vllm_run(res, "p5b-pc", "20261111T000001-abcdef1", 10.0, card=CARD_A, phase=5)
    _set_clock(rd, 1002.0)
    _sweep(res, "p5b-pc", 10.0, 100.0, [100.0, 120.0], [rd.name], window_s=None)
    rd = vllm_run(res, "p6a-pc", "20261112T000001-abcdef1", 5.625, card=CARD_B, phase=6)
    _set_clock(rd, 561.0)
    _sweep(res, "p6a-pc", 5.625, 56.25, [56.25, 62.5], [rd.name])
    _sweep(res, "p6a-pc", 5.625, 56.25, [56.25, 62.5], [rd.name], file="sweep-relaxed.json", tier="relaxed")
    (_, cfgs), = figures.f3_groups(res).items()
    names = sorted(cfgs)
    assert names == ["vllm FP16 (prefix cache on) [card GPU-aaaaaaaa, 1002 MHz; v1.5 protocol (≈ 12–45 s windows)]",
                     "vllm FP16 (prefix cache on) [card GPU-bbbbbbbb, 561 MHz]"]
    assert cfgs[names[1]]["relaxed"]["users"] == 56.25 and cfgs[names[1]]["strict"]["users"] == 56.25


def test_f3_speech_sweeps_are_separate_and_an_open_bracket_is_an_upper_bound(tmp_path):
    res = tmp_path / "results"
    text = vllm_run(res, "text-recheck", "20261112T000001-abcdef1", 11.38, backend={"gpu_memory_utilization": 0.7},
                    card=CARD_A, phase=6)
    _set_clock(text, 675.0)
    _sweep(res, "text-recheck", 11.38, 113.8, [113.8, 126.5], [text.name])
    for exp, batching, rid in (("sp-none", {"kind": "none"}, "20261112T000002-abcdef1"),
                               ("sp-dyn8", {"kind": "dynamic", "max_batch": 8, "max_wait_ms": 50},
                                "20261112T000003-abcdef1")):
        rd = vllm_run(res, exp, rid, 0.1875, backend={"gpu_memory_utilization": 0.7}, models=SPEECH_MODELS,
                      card=CARD_A, phase=6)
        _speech_meta(rd, batching)
        _set_clock(rd, 690.0)
    _sweep(res, "sp-none", 0.1875, 1.875, [1.875, 2.188], ["20261112T000002-abcdef1"])
    _sweep(res, "sp-dyn8", None, None, [None, 2.5], [])
    groups = figures.f3_groups(res)
    text_g = next(v for (p, m), v in groups.items() if not m.endswith("(speech)"))
    speech_g = next(v for (p, m), v in groups.items() if m.endswith("(speech)"))
    assert list(text_g) == ["vllm FP16 (prefix cache on, gmu 0.7) [card GPU-aaaaaaaa, 675 MHz]"]
    assert text_g[list(text_g)[0]]["strict"]["users"] == 113.8  # never overwritten by a speech sweep
    none = speech_g["vllm FP16 (prefix cache on, gmu 0.7) + ASR batch 1 [card GPU-aaaaaaaa, 690 MHz]"]
    assert none["strict"]["users"] == 1.875
    dyn = next(v for k, v in speech_g.items() if "dynamic(8" in k)["strict"]
    assert dyn["kind"] == "censored" and dyn["upper_users"] == 2.5 and "unresolved" in dyn["label"]


# --- F5 rows carry their card clock ----------------------------------------------------------------------------------

def test_f5_resolve_reads_the_relaxed_file_and_the_card_clock(tmp_path):
    res = tmp_path / "results"
    rd = vllm_run(res, "rc", "20261112T000001-abcdef1", 9.0, card=CARD_B)
    _set_clock(rd, 561.0)
    _sweep(res, "rc", 9.0, 90.0, [90.0, 101.2], [rd.name])
    _sweep(res, "rc", 9.0, 90.0, [90.0, 101.2], [rd.name], file="sweep-relaxed.json", tier="relaxed")
    spec = [{"name": "best", "strict": {"kind": "sweep", "exp": "rc"},
             "relaxed": {"kind": "sweep", "exp": "rc", "file": "sweep-relaxed.json"},
             "tok": {"kind": "sweep_tok", "exp": "rc", "file": "sweep-relaxed.json"}}]
    (row,) = figures.f5_resolve(res, spec)
    assert row["relaxed"]["users"] == 90.0 and row["card"] == "GPU-bbbbbbbb" and row["clock_mhz"] == 561.0


# --- F8 by measured load level ---------------------------------------------------------------------------------------

def _speech_run(res, exp, rid, rate, asr_p50):
    rd = make_run(res / exp, rid, rate, 0.0, platform="kaggle")
    s = json.loads((rd / "summary.json").read_text())
    stage = {"p50": asr_p50, "p95": asr_p50 * 2}
    keys = ("upload_ms", "asr_gateway_ms", "asr_queue_ms", "asr_compute_ms", "asr_encoder_ms", "gateway_other_ms",
            "llm_ttft_ms", "decode_ms", "ttft_speech_ms")
    s["speech"] = {"stages_ms": {k: dict(stage) for k in keys}}
    (rd / "summary.json").write_text(json.dumps(s))
    return rd


def test_f8_levels_select_runs_and_mark_levels_with_fewer_than_3_runs(tmp_path):
    res = tmp_path / "results"
    for k, a in enumerate((300.0, 400.0, 500.0)):
        _speech_run(res, "sweep", f"20261112T00000{k}-abcdef1", 0.1875, a)
    _speech_run(res, "sweep", "20261112T000009-abcdef1", 0.125, 100.0)
    levels = [{"label": "below capacity", "exp": "sweep", "run_ids": ["20261112T000009-abcdef1"]},
              {"label": "at capacity", "exp": "sweep", "run_ids": [f"20261112T00000{k}-abcdef1" for k in range(3)]},
              {"label": "missing", "exp": "nope", "run_ids": None}]
    t = figures.f8_table(res, levels)
    below, at = t["rows"]
    assert below["level"] == "below capacity" and below["n_runs"] == 1 and below["few_runs"]
    assert below["asr_compute_ms"]["p50"] == 100.0 and below["offered_rps"] == 0.125
    assert at["n_runs"] == 3 and not at["few_runs"] and at["asr_compute_ms"]["p50"] == 400.0
    assert figures.plot_f8(t, "F8", tmp_path / "f8.png").exists()


# --- ASR overlap split (co-location interference) --------------------------------------------------------------------

def _rec(i, asr_end_s, compute_ms, first_s, last_s, warmup=False):
    ns = 1_000_000_000
    return {"i": i, "status": "ok", "warmup": warmup, "t_asr_event_ns": int(asr_end_s * ns),
            "t_first_ns": int(first_s * ns), "t_last_ns": int(last_s * ns),
            "asr_timing": {"compute_ms": compute_ms, "encoder_ms": compute_ms / 2, "queue_ms": 0.0}}


def test_asr_overlap_coverage_hand_computed():
    # request 0: ASR [9.0, 10.0]; its own LLM activity [10.0, 13.0]
    # request 1: ASR [11.0, 12.0] (fully inside request 0's LLM activity); LLM [12.0, 14.0]
    # request 2: ASR [13.5, 14.5]: request 1's LLM covers [13.5, 14.0] = 50 %; its own LLM starts at 14.5
    recs = [_rec(0, 10.0, 1000.0, 10.05, 13.0, warmup=True), _rec(1, 12.0, 1000.0, 12.05, 14.0),
            _rec(2, 14.5, 1000.0, 14.55, 16.0)]
    rows = speech.asr_overlap(recs)
    assert [r["i"] for r in rows] == [1, 2]  # measured only; warm-up still counts as an overlapper
    assert rows[0]["coverage"] == pytest.approx(1.0) and rows[1]["coverage"] == pytest.approx(0.5)
    split = speech.overlap_split(rows)
    assert split["alone"]["n"] == 0 and split["overlapped"]["n"] == 2  # any coverage > 0 counts as overlapped
    assert split["overlapped"]["compute_ms"]["p50"] == pytest.approx(1000.0)


def test_asr_overlap_alone_when_no_other_llm_activity():
    recs = [_rec(0, 10.0, 400.0, 10.05, 11.0), _rec(1, 20.0, 380.0, 20.05, 21.0)]
    split = speech.overlap_split(speech.asr_overlap(recs))
    assert split["alone"]["n"] == 2 and split["overlapped"]["n"] == 0
    assert split["alone"]["compute_ms"]["p50"] == pytest.approx(390.0)


# --- two processes on one GPU: busy time per process from their own traces -------------------------------------------

def _kernel_trace(intervals):
    return {"traceEvents": [{"ph": "X", "cat": "kernel", "name": n, "pid": 0, "tid": 7, "ts": a, "dur": b - a,
                             "args": {"device": 0}} for a, b, n in intervals]}


def test_two_process_busy_hand_computed():
    # process A (e.g. vLLM): window [0, 100], kernels [0, 40] + [50, 100] -> busy 90 / 100
    # process B (e.g. ASR):  window [80, 200], kernels [80, 95] + [150, 160] + [190, 200] -> busy 35 / 120
    # common window [80, 100]: A busy 20 (80-100), B busy 15 (80-95), both at once 15 -> A only 5, B only 0
    a = _kernel_trace([(0, 40, "gemm"), (50, 100, "gemm")])
    b = _kernel_trace([(80, 95, "fmha"), (150, 160, "gemm"), (190, 200, "gemm")])
    r = ta.two_process_busy(a, b)
    assert r["a"]["window_us"] == 100 and r["a"]["busy_us"] == 90 and r["a"]["busy_frac"] == pytest.approx(0.9)
    assert r["b"]["window_us"] == 120 and r["b"]["busy_us"] == 35
    c = r["common"]
    assert c["window_us"] == 20 and c["a_busy_us"] == 20 and c["b_busy_us"] == 15 and c["both_us"] == 15
    assert c["a_only_us"] == 5 and c["b_only_us"] == 0 and c["idle_us"] == 0


def test_two_process_busy_without_a_common_window():
    r = ta.two_process_busy(_kernel_trace([(0, 10, "k")]), _kernel_trace([(20, 30, "k")]))
    assert r["common"] is None and r["gap_us"] == 10


def test_f2_speech_series_are_named_by_their_asr_policy(tmp_path):
    res = tmp_path / "results"
    for exp, batching, rid in (("sp-none", {"kind": "none"}, "20261112T000002-abcdef1"),
                               ("sp-dyn8", {"kind": "dynamic", "max_batch": 8, "max_wait_ms": 0.0},
                                "20261112T000003-abcdef1")):
        rd = vllm_run(res, exp, rid, 0.25, models=SPEECH_MODELS, card=CARD_A, phase=6)
        _speech_meta(rd, batching)
    (aggs,) = figures.f2_groups(res).values()
    assert sorted(a["config"] for a in aggs) == ["vllm FP16 (prefix cache on) + ASR batch 1",
                                                 "vllm FP16 (prefix cache on) + ASR dynamic(8, 0 ms)"]


# --- verifier round 1, notes 2-4 -------------------------------------------------------------------------------------

def test_f8_rows_carry_the_achieved_rate_and_name_the_asr_residual_honestly(tmp_path):
    res = tmp_path / "results"
    for k, ach in enumerate((0.418, 0.4181, 0.418)):
        rd = _speech_run(res, "over", f"20261112T00000{k}-abcdef1", 0.5, 760.0)
        s = json.loads((rd / "summary.json").read_text())
        s["achieved_rps"] = ach
        (rd / "summary.json").write_text(json.dumps(s))
    (row,) = figures.f8_table(res, [{"label": "overload", "exp": "over", "run_ids": None}])["rows"]
    assert row["offered_rps"] == 0.5 and row["achieved_rps"] == pytest.approx(0.418)
    assert "0.418" in figures._f8_ylabel(row)  # the label states the rate actually measured
    name = dict(figures.F8_TTFT_PARTS)["asr_http_ms"]
    assert "overhead" not in name and "queue" in name  # a difference of P50s, not an HTTP-only cost


def test_f3_tiers_speech_has_only_the_speech_slo():
    assert figures.f3_tiers("m + openai/whisper-large-v3-turbo (speech)") == (("strict", "speech SLO"),)
    assert [t for t, _ in figures.f3_tiers("meta-llama/Llama-3.2-3B-Instruct")] == ["strict", "relaxed"]


def test_replay_rows_name_the_card_and_clock_of_their_service_time_runs(tmp_path):
    res = tmp_path / "results"
    for k, mhz in enumerate((700.0, 705.0, 710.0)):
        _set_clock(vllm_run(res, "svc", f"20261112T00000{k}-abcdef1", 1.0, card=CARD_A), mhz)
    assert figures.exp_card_clock(res, "svc") == ("GPU-aaaaaaaa", 705.0)


def test_f5_clock_comes_from_the_capacity_runs_when_strict_is_censored(tmp_path):
    """P7 F5: O1 strict is censored and cited from P4 (another card). The step's clock label must be the relaxed
    capacity point's clock (p7a), not the cited censored runs' (found in the first P7 F5: 642 MHz instead of p7a's)."""
    res = tmp_path / "results"
    cens = vllm_run(res, "cens", "20261110T000001-abcdef1", 0.05, card=CARD_B)
    _set_clock(cens, 642.0)
    (res / "cens" / "sweep.json").write_text(json.dumps({"method": "censored strict test", "upper_bound_users": 0.5}))
    rd = vllm_run(res, "o1", "20261112T000001-abcdef1", 0.7)
    _set_clock(rd, 1021.0)
    _sweep(res, "o1", 0.7, 7.0, [7.0, 7.875], [rd.name])
    spec = [{"name": "O1", "strict": {"kind": "censored", "exp": "cens"}, "relaxed": {"kind": "sweep", "exp": "o1"},
             "tok": {"kind": "sweep_tok", "exp": "o1"}}]
    (row,) = figures.f5_resolve(res, spec)
    assert row["clock_mhz"] == 1021.0
