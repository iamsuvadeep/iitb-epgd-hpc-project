"""Roofline predictions (analysis/roofline.py): hand-computed numbers and same-card roofs matching."""

import json

import pytest

from llmserve.analysis import roofline

R = roofline.Roofs(bw_gbps=100.0, tflops_sustained=10.0, tflops_burst=20.0)
M = {"weight_bytes": 1e9, "n_params": 1e9, "kv_bytes_per_token": 1e6, "roofs": R}


def test_decode_step_hand_computed():
    # B = 4 rows over 100 positions: bytes = 1e9 + 4·100·1e6 = 1.4e9 -> 14 ms at 100 GB/s; FLOPs = 2·1e9·4 = 8e9 ->
    # 0.8 ms at 10 TFLOP/s; memory-bound
    p = roofline.decode_step(4, 100, **M)
    assert p["bytes"] == pytest.approx(1.4e9) and p["flops"] == pytest.approx(8e9)
    assert p["mem_s"] == pytest.approx(0.014) and p["compute_s"] == pytest.approx(0.0008)
    assert p["t_s"] == pytest.approx(0.014) and p["bound"] == "memory"
    assert roofline.decode_step(4, 100, **M, sustained=False)["compute_s"] == pytest.approx(0.0004)


def test_prefill_hand_computed():
    # B = 2 prompts of 500 tokens: FLOPs = 2·1e9·1000 = 2e12 -> 0.2 s; bytes = 1e9 + 1000·1e6 = 2e9 -> 20 ms
    p = roofline.prefill(2, 500, **M)
    assert p["t_s"] == pytest.approx(0.2) and p["bound"] == "compute"
    assert p["intensity"] == pytest.approx(1000.0)


def test_crossover_batch():
    m = {**M, "kv_bytes_per_token": 1e4}
    # W/bw = 10 ms; per row: 2N/F = 0.2 ms of compute vs ctx·kv/bw = 100·1e4/1e11 = 0.01 ms of KV traffic
    b = roofline.crossover_batch(100, **m)
    assert b == pytest.approx(0.01 / (2e-4 - 1e-5))
    p = roofline.decode_step(b, 100, **m)
    assert p["mem_s"] == pytest.approx(p["compute_s"])
    assert roofline.crossover_batch(100, **M) is None  # KV traffic per row outruns its FLOPs: never compute-bound


def _roofs_json(run_id, copy_gbps):
    return {"run_id": run_id, "exp_id": "r", "roofs": {"bandwidth_gbps": copy_gbps, "fp16_tflops": 42.0},
            "matmul": {"2048": {"tflops": {"median": 42.0}}, "8192": {"tflops": {"median": 24.0}}}}


def test_roofs_from_json_uses_the_largest_matmul_as_sustained():
    r = roofline.Roofs.from_json(_roofs_json("x", 239.0))
    assert (r.bw_gbps, r.tflops_sustained, r.tflops_burst) == (239.0, 24.0, 42.0)


def test_roofs_for_matches_the_same_card_nearest_in_time(tmp_path):
    res = tmp_path / "results"

    def mk(exp, run_id, uuid, roofs=None):
        d = res / exp / run_id
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"hardware": {"backend_gpu": {"uuid": uuid}}}))
        if roofs is not None:
            (d / "roofs.json").write_text(json.dumps(roofs))
        return d

    mk("roofs", "20261110T100000-a", "GPU-aaaa", _roofs_json("20261110T100000-a", 230.0))
    mk("roofs", "20261110T120000-a", "GPU-aaaa", _roofs_json("20261110T120000-a", 240.0))
    mk("roofs", "20261110T120500-b", "GPU-bbbb", _roofs_json("20261110T120500-b", 200.0))
    run = mk("bench", "20261110T121000-a", "GPU-aaaa")
    r, how = roofline.roofs_for(res, run)
    assert r.bw_gbps == 240.0 and r.card == "GPU-aaaa" and "same card" in how
    other = mk("bench", "20261110T121000-c", "GPU-cccc")
    assert roofline.roofs_for(res, other)[0] is None
