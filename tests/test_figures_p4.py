"""P4 figures: F1 (batch lever vs roofline), F2 tier lines + tiered replays, F3 capacity tiers, head-of-line table."""

import json

import pytest

from llmserve.analysis import figures

UUID = "GPU-aaaaaaaa-0000-0000-0000-000000000000"


def _meta(d, uuid=UUID, **extra):
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps({"hardware": {"backend_gpu": {"uuid": uuid}}, **extra}))


def _point(b, step_ms, prompt_max=200, full_steps=19):
    st = {"median": step_ms, "min": step_ms * 0.99, "max": step_ms * 1.01}
    tok = {"median": b * 1e3 / step_ms, "min": b * 1e3 / step_ms, "max": b * 1e3 / step_ms}
    return {"batch_size": b, "oom": False, "prompt_max": prompt_max, "full_steps": full_steps, "step_full_ms": st,
            "decode_tok_s": tok, "useful_tok_s": tok, "computed_tok_s": tok, "waste_frac": 0.1,
            "peak_mem_mb": {"median": 7000.0, "min": 7000.0, "max": 7000.0}}


def _results_with_batchbench(tmp_path):
    res = tmp_path / "results"
    rf = res / "roofs" / "20261110T100000-aaaaaaa"
    _meta(rf)
    (rf / "roofs.json").write_text(json.dumps({
        "run_id": rf.name, "exp_id": "roofs", "roofs": {"bandwidth_gbps": 100.0, "fp16_tflops": 20.0},
        "matmul": {"2048": {"tflops": {"median": 20.0}}, "8192": {"tflops": {"median": 10.0}}}}))
    bb = res / "p4-batchbench" / "20261110T101000-aaaaaaa"
    _meta(bb)
    (bb / "batchbench.json").write_text(json.dumps({
        "run_id": bb.name, "exp_id": "p4-batchbench", "model": "m", "device": "cuda", "weight_bytes": 1e9,
        "n_params": 1e9, "kv_bytes_per_token": 1e5, "oom_at": 8,
        "points": [_point(1, 15.0), _point(4, 16.0), {"batch_size": 8, "oom": True}]}))
    return res, bb


def test_f1_table_predictions_hand_computed(tmp_path):
    res, bb = _results_with_batchbench(tmp_path)
    t = figures.f1_table(res, bb)
    assert t["roofs"]["bw_gbps"] == 100.0 and "same card" in t["roofs_match"] and t["oom_at"] == 8
    r1, r4 = t["rows"]
    # context = padded prompt 200 + (19 + 1) / 2 = 210 positions
    assert r1["ctx"] == 210
    # B=1: bytes = 1e9 + 210·1e5 = 1.021e9 -> 10.21 ms at 100 GB/s; FLOPs 2e9 -> 0.2 ms at 10 TFLOP/s (sustained)
    assert r1["pred_roof_ms"] == pytest.approx(10.21) and r1["pred_bound"] == "memory"
    # B=4: bytes = 1e9 + 4·210·1e5 = 1.084e9 -> 10.84 ms
    assert r4["pred_roof_ms"] == pytest.approx(10.84) and r4["pred_compute_ms"] == pytest.approx(0.8)
    # fixed overhead from B=1: 15 - 10.21 = 4.79 ms, added to every B
    assert t["overhead_ms"] == pytest.approx(4.79)
    assert r4["pred_roof_plus_overhead_ms"] == pytest.approx(10.84 + 4.79)
    out = figures.plot_f1(t, "F1 test", tmp_path / "f1.png")
    assert out.exists() and out.stat().st_size > 10_000


def test_f1_without_same_card_roofs_has_no_prediction(tmp_path):
    res, bb = _results_with_batchbench(tmp_path)
    _meta(bb, uuid="GPU-bbbbbbbb")
    t = figures.f1_table(res, bb)
    assert t["roofs"] is None and "no roofs run on card" in t["roofs_match"]
    assert "pred_roof_ms" not in t["rows"][0]
    assert figures.plot_f1(t, "F1 test", tmp_path / "f1.png").exists()


def test_replay_tiers_reads_both_layouts():
    v13 = {"capacity": {"capacity_users": 0.24}, "per_rate": [], "label": "x", "reportable": True}
    assert list(figures.replay_tiers(v13)) == ["strict"]
    v14 = {"tiers": {"strict": {"capacity": {"capacity_users": 0.24}}, "relaxed": {"capacity": {}}}}
    assert list(figures.replay_tiers(v14)) == ["strict", "relaxed"]


def test_config_label():
    assert figures.config_label({"name": "hf_sequential"}) == "hf_sequential"
    assert figures.config_label({"name": "hf_batched", "policy": {"kind": "static", "batch_size": 8,
                                                                  "timeout_ms": 500}}) == \
        "hf_batched static(B=8, timeout 500 ms)"
    assert figures.config_label({"name": "hf_batched", "policy": {"kind": "dynamic", "max_batch": 16,
                                                                  "max_wait_ms": 0}}) == \
        "hf_batched dynamic(max 16, wait 0 ms)"


def test_plot_f3_draws_bars_replays_and_censored_markers(tmp_path):
    cfgs = {"hf_sequential": {"strict": {"kind": "replay", "users": 0.24, "upper_users": None, "label": "v",
                                         "reportable": True, "source": "r"},
                              "relaxed": {"kind": "replay", "users": 1.36, "upper_users": None, "label": "nv",
                                          "reportable": False, "source": "r"}},
            "hf_batched dynamic(max 16, wait 0 ms)": {
                "strict": {"kind": "censored", "users": None, "upper_users": 0.5, "label": "< 0.05",
                           "reportable": True, "source": "c"},
                "relaxed": {"kind": "sweep", "users": 6.0, "upper_users": None, "label": "s", "reportable": True,
                            "source": "s"}},
            "not yet run": {}}
    assert figures.plot_f3(cfgs, "F3 test", tmp_path / "f3.png").exists()


def test_hol_table_marks_requests_that_arrive_during_a_batch(tmp_path):
    """Two batches on the client's clock: [1.0, 3.0] s and [3.0, 4.0] s. A request sent at 2.0 s arrived while the
    first batch ran: it is blocked for 3.0 - 2.0 = 1.0 s; requests sent at 1.0 s (start of batch 1, it is in it)
    and 5.0 s (GPU idle) are not."""
    rd = tmp_path / "exp" / "20261110T000000-aaaaaaa"
    _meta(rd, exp_id="exp", offered_rps=0.5, platform="kaggle", models=[{"id": "m"}],
          config={"backend": {"name": "hf_batched", "policy": {"kind": "dynamic", "max_batch": 4,
                                                                "max_wait_ms": 0}}})
    s = 1_000_000_000

    def rec(send, first, warm=False):
        return {"t_send_ns": send * s, "t_first_ns": first * s, "t_last_ns": first * s + 1, "status": "ok",
                "warmup": warm, "n_out": 2, "chunk_times_ns": [first * s, first * s + 1]}

    recs = [rec(0.5, 1.2, warm=True), rec(1.0, 1.2), rec(2.0, 3.3), rec(5.0, 5.2)]
    (rd / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    bat = [{"t_start_ns": 1 * s, "t_end_ns": 3 * s, "gen_lens": [5, 3], "prefill_s": 0.2},
           {"t_start_ns": 3 * s, "t_end_ns": 4 * s, "gen_lens": [4], "prefill_s": 0.3}]
    (rd / "server.log").write_text("INFO: started\n" + "".join(f"batch {json.dumps(b)}\n" for b in bat))
    t = figures.hol_table(rd)
    assert [r["busy_at_arrival"] for r in t["rows"]] == [False, True, False]
    assert t["rows"][1]["blocked_s"] == pytest.approx(1.0) and t["n_busy"] == 1 and t["n_idle"] == 2
    assert t["rows"][1]["ttft_s"] == pytest.approx(1.3)
    assert t["config"] == "hf_batched dynamic(max 4, wait 0 ms)" and len(t["batches"]) == 2
    assert figures.plot_hol(t, tmp_path / "hol.png").exists()


def test_config_label_distinguishes_vllm_configurations():
    """P5: F2/F3 must never merge vLLM prefix-off, prefix-on and INT4 (and an eager ablation) into one series."""
    from llmserve.analysis import figures

    base = {"name": "vllm", "quantization": None, "enable_prefix_caching": False, "enforce_eager": False}
    labels = {figures.config_label(base),
              figures.config_label({**base, "enable_prefix_caching": True}),
              figures.config_label({**base, "quantization": "awq", "enable_prefix_caching": True}),
              figures.config_label({**base, "enforce_eager": True})}
    assert len(labels) == 4
    assert figures.config_label(base) == "vllm FP16 (prefix cache off)"
    colors = figures.config_colors(list(labels) + ["hf_sequential"])
    assert colors["hf_sequential"] == figures.BASELINE_COLOR and figures.BASELINE_COLOR not in {
        colors[x] for x in labels}  # the baseline's colour stays the baseline's
