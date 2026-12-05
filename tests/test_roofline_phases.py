"""Per-phase roofline figures (R3–R7): every point is arithmetic from measured inputs against same-card roofs."""

import json

import pytest

from llmserve.analysis import figure_specs, roofline_phases

CARD = "GPU-00e9fc92-376e-645e-72ef-d8c6e3ada77f"
OTHER = "GPU-11111111-376e-645e-72ef-d8c6e3ada77f"
N, W, KV = 3.0e9, 6.0e9, 100_000.0


def meta(rd, card=CARD):
    (rd / "meta.json").write_text(json.dumps({"run_id": rd.name, "hardware": {"backend_gpu": {"uuid": card}}}))


def results_dir(tmp_path):
    res = tmp_path / "results"
    (res / "workload").mkdir(parents=True)
    (res / "workload" / "fleurs_en_hi_test.stats.json").write_text(
        json.dumps({"tokens": {"llm_s": {"prompt_tokens": {"mean": 200.0}}}}))
    rd = res / "p9-roofs" / "20261109T100000-abcdef0"
    rd.mkdir(parents=True)
    meta(rd)
    (rd / "roofs.json").write_text(json.dumps({
        "run_id": rd.name, "exp_id": "p9-roofs",
        "roofs": {"bandwidth_gbps": 200.0, "read_bandwidth_gbps": 250.0, "fp16_tflops": 40.0},
        "matmul": {"2048": {"tflops": {"median": 40.0}}, "8192": {"tflops": {"median": 20.0}}}}))
    return res


def svc(res, exp, run_id, tpot, ttft, n_out, card=CARD, weights=None, n_params=N):
    rd = res / exp / run_id
    rd.mkdir(parents=True)
    meta(rd, card)
    backend = ({"server_facts": {"weights_gb": weights}} if weights else
               {"before": {"load": {"n_params": n_params, "weight_bytes": W}}})
    (rd / "summary.json").write_text(json.dumps({
        "latency": {"tpot_s": {"p50": tpot}, "ttft_s": {"p50": ttft}}, "output_len": {"mean": n_out},
        "output_tokens_per_s": None, "backend": backend}))
    return rd


MODELS = {"llm_s": {"params_from": "p9-svc/20261109T110000-abcdef0", "kv_bytes_per_token": KV}}


def test_batch1_decode_point_is_two_n_flops_over_weight_and_kv_bytes(tmp_path):
    res = results_dir(tmp_path)
    svc(res, "p9-svc", "20261109T110000-abcdef0", tpot=0.040, ttft=0.10, n_out=60)
    svc(res, "p9-svc", "20261109T111000-abcdef0", tpot=0.042, ttft=0.12, n_out=60)
    phase = {"phase": "P9", "title": "t", "points": [{"kind": "b1", "label": "d", "exp": "p9-svc"},
                                                     {"kind": "prefill", "label": "p", "exp": "p9-svc"}]}
    t = roofline_phases.phase_table(res, phase, MODELS, figure_specs.WHISPER_ENCODER)
    d, p = t["points"]
    byts = W + (200.0 + 30.0) * KV  # ctx = prompt + half the output
    assert d["intensity"] == pytest.approx(2 * N / byts)
    assert d["tflops"] == pytest.approx(2 * N / 0.041 / 1e12)  # median TPOT over runs
    assert d["frac_of_roof"] == pytest.approx(d["tflops"] / (d["intensity"] * 0.2))
    assert d["bound"] == "memory"
    assert p["intensity"] == pytest.approx(2 * N * 200 / (W + 200 * KV))
    assert p["tflops"] == pytest.approx(2 * N * 200 / 0.11 / 1e12)
    assert t["roofs"]["copy_gbps"] == 200.0 and t["roofs"]["large_matmul_tflops"] == 20.0  # largest matmul
    assert t["card"] == CARD


def test_capacity_point_uses_littles_law_and_flags_another_card(tmp_path):
    res = results_dir(tmp_path)
    svc(res, "p9-svc", "20261109T110000-abcdef0", tpot=0.04, ttft=0.1, n_out=60)
    sw = res / "p9-sweep"
    rd = svc(res, "p9-sweep", "20261109T120000-abcdef0", tpot=0.08, ttft=0.2, n_out=60, card=OTHER, weights=6.0)
    s = json.loads((rd / "summary.json").read_text())
    s["output_tokens_per_s"] = 500.0
    (rd / "summary.json").write_text(json.dumps(s))
    (sw / "sweep.json").write_text(json.dumps({
        "tier": "strict", "capacity_rps": 8.0, "capacity_users": 80.0,
        "points": [{"rate_rps": 4.0, "run_ids": []}, {"rate_rps": 8.0, "run_ids": [rd.name]}]}))
    phase = {"phase": "P9", "title": "t", "points": [{"kind": "b1", "label": "d", "exp": "p9-svc"},
                                                     {"kind": "capacity", "label": "c", "exp": "p9-sweep"}]}
    t = roofline_phases.phase_table(res, phase, MODELS, figure_specs.WHISPER_ENCODER)
    c = t["points"][1]
    assert c["streams"] == pytest.approx(500.0 * 0.08)  # L = λ_tokens × W
    w = 6.0 * 2**30  # vLLM reports GiB
    assert c["intensity"] == pytest.approx(2 * N * 40 / (w + 40 * 230 * KV))
    assert c["tflops"] == pytest.approx(2 * N * 500.0 / 1e12)  # decode FLOP/s = 2N × tokens/s
    assert c["users"] == 80.0 and c["same_card"] is False and t["points"][0]["same_card"] is True


def test_encoder_point_is_compute_bound_from_the_model_shape(tmp_path):
    res = results_dir(tmp_path)
    rd = res / "p9-asrbench" / "20261109T130000-abcdef0"
    rd.mkdir(parents=True)
    meta(rd)
    (rd / "asrbench.json").write_text(json.dumps({"groups": {"short": [
        {"batch_size": 1, "oom": False,
         "repeats": [{"encoder_ms": 150.0}, {"encoder_ms": 146.0}, {"encoder_ms": 148.0}]},
        {"batch_size": 2, "oom": True, "repeats": []}]}}))
    enc = {"d_model": 1280, "layers": 32, "positions": 1500}
    phase = {"phase": "P9", "title": "t", "points": [{"kind": "encoder", "label": "enc", "batches": [1, 2],
                                                      "run": "p9-asrbench/20261109T130000-abcdef0"}]}
    t = roofline_phases.phase_table(res, phase, MODELS, enc)
    (p,) = t["points"]  # OOM batch skipped
    params = 12 * 1280**2 * 32
    flops = 2 * params * 1500 + 4 * 1500**2 * 1280 * 32
    assert p["tflops"] == pytest.approx(flops / 0.148 / 1e12)
    assert p["bound"] == "compute" and p["frac_of_large_matmul"] == pytest.approx(p["tflops"] / 20.0)
    assert "frac_of_sustained_60s" not in p  # no 60 s test in this roofs run


def test_missing_experiments_give_no_figure(tmp_path):
    res = results_dir(tmp_path)
    phase = {"phase": "P9", "title": "t", "points": [{"kind": "b1", "label": "d", "exp": "p9-absent"}]}
    assert roofline_phases.phase_table(res, phase, MODELS, figure_specs.WHISPER_ENCODER) is None


def test_every_gpu_phase_has_a_roofline_spec():
    assert [p["phase"] for p in figure_specs.ROOFLINE_PHASES] == ["P3", "P4", "P5", "P6", "P7a", "P7b"]


def test_a_point_with_missing_inputs_is_skipped_not_fatal(tmp_path):
    res = results_dir(tmp_path)
    rd = res / "p9-svc" / "20261109T110000-abcdef0"
    rd.mkdir(parents=True)
    meta(rd)
    (rd / "summary.json").write_text(json.dumps({"output_len": {"mean": 60}}))  # no latency, no backend
    phase = {"phase": "P9", "title": "t", "points": [{"kind": "b1", "label": "d", "exp": "p9-svc"}]}
    assert roofline_phases.phase_table(res, phase, MODELS, figure_specs.WHISPER_ENCODER) is None
