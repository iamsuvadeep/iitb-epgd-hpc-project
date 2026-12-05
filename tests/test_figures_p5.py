"""P5 figures: vLLM configuration names, card-split F3, INT4 in its base model's figures, per-phase F2, F4 memory
breakdown and the F5 waterfall (SPEC 9.3)."""

import json

import pytest

from llmserve.analysis import figures
from tests.test_analysis import make_run

CARD_A = "GPU-aaaaaaaa-0000-0000-0000-000000000000"
CARD_B = "GPU-bbbbbbbb-0000-0000-0000-000000000000"
VLLM = {"name": "vllm", "quantization": None, "enable_prefix_caching": True, "enforce_eager": False,
        "enable_chunked_prefill": None, "max_num_batched_tokens": None}
FP16 = [{"id": "meta-llama/Llama-3.2-3B-Instruct", "revision": "r", "role": "llm_s"}]
INT4 = [{"id": "x/llama-awq", "revision": "q", "role": "llm_s_int4"},
        {"id": "meta-llama/Llama-3.2-3B-Instruct", "revision": "r", "role": "tokenizer"}]


def vllm_run(res, exp, run_id, rate, backend=None, models=FP16, card=CARD_A, phase=5):
    rd = make_run(res / exp, run_id, rate, 0.0, platform="kaggle")
    meta = json.loads((rd / "meta.json").read_text())
    meta["models"] = models
    meta["hardware"]["backend_gpu"] = {"index": 0, "uuid": card}
    meta["config"] = {"backend": {**VLLM, **(backend or {})}, "series": None, "phase": phase}
    (rd / "meta.json").write_text(json.dumps(meta))
    return rd


def sweep(res, exp, users, tier="strict"):
    (res / exp / "sweep.json").write_text(json.dumps({
        "tier": tier, "censored": False, "capacity_rps": users / 10, "capacity_users": users,
        "bracket_rps": [users / 10, users / 10 + 1], "bracket_users": [users, users + 10], "note": None}))


def test_config_label_names_chunked_prefill_and_keeps_old_labels():
    assert figures.config_label(VLLM) == "vllm FP16 (prefix cache on)"  # P5 session-1 labels unchanged
    chk = figures.config_label({**VLLM, "enable_chunked_prefill": True, "max_num_batched_tokens": 512})
    assert chk == "vllm FP16 (prefix cache on, chunked prefill 512)"
    assert figures.config_label({**VLLM, "enable_chunked_prefill": False}) == "vllm FP16 (prefix cache on)"


def test_group_model_puts_int4_with_its_base_model():
    assert figures.group_model(FP16) == "meta-llama/Llama-3.2-3B-Instruct"
    assert figures.group_model(INT4) == "meta-llama/Llama-3.2-3B-Instruct"
    other = [{"id": "dev/model", "revision": None, "role": "dev"}]
    assert figures.group_model(other) == "dev/model"


def test_f3_never_merges_cards_and_holds_int4(tmp_path):
    res = tmp_path / "results"
    vllm_run(res, "s1-pc", "20261110T000001-abcdef1", 4.0, card=CARD_A)
    sweep(res, "s1-pc", 40.0)
    vllm_run(res, "s2-pc", "20261111T000001-abcdef1", 4.0, card=CARD_B)
    sweep(res, "s2-pc", 100.0)
    vllm_run(res, "s2-int4", "20261111T000002-abcdef1", 4.0, backend={"quantization": "awq"}, models=INT4,
             card=CARD_B)
    sweep(res, "s2-int4", 70.0)
    (group,) = figures.f3_groups(res).items()
    (plat, model), cfgs = group
    assert model == "meta-llama/Llama-3.2-3B-Instruct"
    p5 = "; " + figures.P5_PROTOCOL  # v1.6/P6-AC0(c): P5 sweeps (no 60 s window) carry the v1.5-protocol label
    assert cfgs[f"vllm FP16 (prefix cache on) [card GPU-aaaaaaaa{p5}]"]["strict"]["users"] == 40.0
    assert cfgs[f"vllm FP16 (prefix cache on) [card GPU-bbbbbbbb{p5}]"]["strict"]["users"] == 100.0
    # every swept row names its card (v1.7: always, not only when the figure holds several)
    assert cfgs[f"vllm INT4-AWQ (prefix cache on) [card GPU-bbbbbbbb{p5}]"]["strict"]["users"] == 70.0


def test_f2_labels_cards_when_a_figure_holds_several(tmp_path):
    res = tmp_path / "results"
    vllm_run(res, "s1-pc", "20261110T000001-abcdef1", 4.0, card=CARD_A)
    vllm_run(res, "s2-pc", "20261111T000001-abcdef1", 4.0, card=CARD_B)
    (series,) = figures.f2_groups(res).values()
    assert sorted(a["label"] for a in series) == ["s1-pc [card GPU-aaaaaaaa]", "s2-pc [card GPU-bbbbbbbb]"]


def test_wrap_label_keeps_text_and_bounds_width():
    s = "p5b-fp16pc-chk-sweep-relaxed, p5b-fp16pc-chk-sweep-strict: strict capacity 180 users [card GPU-6326f303]"
    w = figures.wrap_label(s, 60)
    assert w.replace("\n", " ") == s and max(len(x) for x in w.split("\n")) <= 60


def test_make_all_writes_a_per_phase_f2_when_a_group_spans_phases(tmp_path):
    res = tmp_path / "results"
    vllm_run(res, "p4ish", "20261110T000001-abcdef1", 1.0, phase=4)
    vllm_run(res, "p5ish", "20261111T000001-abcdef1", 4.0, phase=5)
    names = {p.name for p in figures.make_all(tmp_path)}
    stem = "F2_latency_kaggle_meta-llama-llama-3-2-3b-instruct"
    assert {f"{stem}.png", f"{stem}_p4.png", f"{stem}_p5.png"} <= names


# --- F4 memory breakdown --------------------------------------------------------------------------------------------

def _memory_run(res, exp, run_id, weights, kv, act=1.18, non_torch=0.05, quant=None, nvml_peak_mb=13111.0):
    rd = vllm_run(res, exp, run_id, 1.0, backend={"quantization": quant}, models=INT4 if quant else FP16)
    s = json.loads((rd / "summary.json").read_text())
    s["backend"] = {"server_facts": {"gpu_blocks": int(kv * 1000), "kv_capacity_tokens": int(kv * 16000)},
                    "server_log": {"memory_gib": {"total_gpu": 14.56, "budget": 13.11, "weights": weights,
                                                  "kv_cache": kv, "activation_peak": act, "non_torch": non_torch,
                                                  "gpu_memory_utilization": 0.9},
                                   "cuda_graph": {"seconds": 20, "gib": 0.17}}}
    (rd / "summary.json").write_text(json.dumps(s))
    (rd / "gpu.csv").write_text(f"t_ns,device,mem_used_mb\n1,0,500\n2,0,{nvml_peak_mb}\n3,1,15000\n")
    return rd


def test_f4_table_splits_vllm_budget_and_checks_nvml(tmp_path):
    res = tmp_path / "results"
    _memory_run(res, "fp16", "20261111T000001-abcdef1", 6.02, 5.86)
    _memory_run(res, "int4", "20261111T000002-abcdef1", 2.14, 9.74, quant="awq", nvml_peak_mb=13357.0)
    t = figures.f4_table(res, ["fp16", "int4"])
    a, b = t["rows"]
    assert a["config"] == "vllm FP16 (prefix cache on)" and b["config"] == "vllm INT4-AWQ (prefix cache on)"
    assert a["weights_gib"] == 6.02 and a["kv_gib"] == 5.86
    # other = budget - weights - KV (activation peak, non-torch memory, rounding in vLLM's log)
    assert a["other_gib"] == pytest.approx(13.11 - 6.02 - 5.86, abs=1e-9)
    assert b["kv_tokens"] == 9740 * 16
    # NVML peak of the backend's device only (device 1 ignored), minus the idle T4's 448 MB
    assert a["nvml_peak_gib"] == pytest.approx((13111.0 - 448) / 1024)
    assert b["kv_gib"] / a["kv_gib"] == pytest.approx(9.74 / 5.86)
    assert figures.plot_f4(t, tmp_path / "f4.png").exists()


# --- F5 waterfall ---------------------------------------------------------------------------------------------------

def test_f5_steps_from_explicit_sources_with_ranges_and_cards(tmp_path):
    steps = [
        {"name": "baseline", "strict": {"users": 0.243}, "relaxed": {"lo": 1.25, "hi": 1.38},
         "tok_s": 9.4, "card": "GPU-32471e19", "sources": ["p3-baseline-replay", "p4-baseline-replay"]},
        {"name": "O1", "strict": {"upper": 0.5}, "relaxed": {"users": 6.0}, "tok_s": 41.3, "card": "GPU-a0ffb577",
         "sources": ["p4-o1-dyn16-sweep"]},
        {"name": "O2", "strict": {"users": 50.0}, "relaxed": {"users": 50.0}, "tok_s": 316.0, "card": "GPU-6326f303",
         "sources": ["p5b-fp16-sweep-strict"]},
    ]
    t = figures.f5_table(steps)
    assert [r["name"] for r in t["rows"]] == ["baseline", "O1", "O2"]
    # the gain vs the previous step uses the relaxed range's ends; a censored strict value gives no ratio
    assert t["rows"][1]["relaxed_gain"] == pytest.approx((6.0 / 1.38, 6.0 / 1.25))
    assert t["rows"][1]["strict_gain"] is None and t["rows"][2]["strict_gain"] is None
    assert t["rows"][2]["relaxed_gain"] == pytest.approx((50.0 / 6.0, 50.0 / 6.0))
    assert t["rows"][2]["tok_gain"] == pytest.approx(316.0 / 41.3)
    with pytest.raises(ValueError):
        figures.f5_table([{"name": "x", "strict": {"users": 1.0}, "relaxed": {"users": 1.0}, "tok_s": 1.0,
                           "card": None, "sources": []}])  # every bar must cite its runs
    assert figures.plot_f5(t, "F5", tmp_path / "f5.png").exists()


def test_f5_ablation_is_compared_with_the_step_it_modifies():
    def mk(n, u, vs=None):
        return {"name": n, "vs": vs, "strict": {"users": u}, "relaxed": {"users": u}, "tok_s": u, "card": "c",
                "sources": ["e"]}

    t = figures.f5_table([mk("a", 10.0), mk("b", 7.0), mk("c", 18.0, vs="a")])
    assert t["rows"][1]["strict_gain"] == pytest.approx((0.7, 0.7))
    assert t["rows"][2]["strict_gain"] == pytest.approx((1.8, 1.8)) and t["rows"][2]["ref"] == "a"


def test_f5_resolve_reads_sweeps_censored_and_replay_ranges(tmp_path):
    res = tmp_path / "results"
    vllm_run(res, "sw", "20261111T000001-abcdef1", 5.0)
    (res / "sw" / "sweep.json").write_text(json.dumps({
        "tier": "strict", "capacity_rps": 5.0, "capacity_users": 50.0, "bracket_users": [50.0, 60.0],
        "points": [{"rate_rps": 5.0, "run_ids": ["20261111T000001-abcdef1"]}]}))
    vllm_run(res, "cens", "20261111T000002-abcdef1", 0.05)
    (res / "cens" / "sweep.json").write_text(json.dumps({"method": "censored strict test", "upper_bound_users": 0.5}))
    svc = make_run(res / "svc", "20261111T000003-abcdef1", 1.0, 0.0, platform="kaggle")
    ref = json.loads((svc / "summary.json").read_text())
    (res / "rep").mkdir()
    cap = lambda u: {"capacity_rps": u / 10, "capacity_users": u}  # noqa: E731
    (res / "rep" / "replay.json").write_text(json.dumps({"inputs": {"service_time_exp": "svc"}, "tiers": {
        "relaxed": {"capacity": cap(1.36), "capacity_uncalibrated": cap(1.375), "capacity_b_factors": cap(1.36),
                    "capacity_b_overall": cap(1.247)}}}))
    spec = [{"name": "base", "strict": {"kind": "censored", "exp": "cens"},
             "relaxed": {"kind": "replay_range", "exp": "rep", "tier": "relaxed"},
             "tok": {"kind": "replay_tok", "exp": "rep", "tier": "relaxed", "ref_run": "svc/20261111T000003-abcdef1"}},
            {"name": "next", "strict": {"kind": "sweep", "exp": "sw"}, "relaxed": {"kind": "sweep", "exp": "sw"},
             "tok": {"kind": "sweep_tok", "exp": "sw"}}]
    a, b = figures.f5_resolve(res, spec)
    assert a["strict"] == {"upper": 0.5, "how": "censored"}
    assert (a["relaxed"]["lo"], a["relaxed"]["hi"], a["relaxed"]["users"]) == (1.247, 1.375, 1.36)
    assert a["tok_s"] == pytest.approx(0.136 * ref["output_len"]["mean"])
    sb = json.loads((res / "sw" / "20261111T000001-abcdef1" / "summary.json").read_text())
    assert b["strict"]["users"] == 50.0 and b["tok_s"] == sb["output_tokens_per_s"]
    assert b["card"] == "GPU-aaaaaaaa" and figures.f5_resolve(res, spec + [{**spec[1], "relaxed": {
        "kind": "sweep", "exp": "missing"}}]) is None
