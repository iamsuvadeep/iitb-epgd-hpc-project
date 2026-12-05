"""Batching simulator (analysis/batchsim.py): hand-computed schedules, the B = 1 limit equals the Lindley recursion
used by trace replay, the least-squares fit recovers known coefficients, and the simulator predicts the real O1
server's TTFT on the fake model."""

import json
import random

import pytest

from llmserve.analysis import batchsim, metrics
from llmserve.analysis.replay import lindley
from llmserve.backends.hf_batched import DynamicPolicy, StaticPolicy

M = batchsim.StepModel(p0=0.1, p_seq=0.0, p_tok=0.0, s0=0.01, s_seq=0.0, s_ctx=0.0)


def test_hand_computed_dynamic_schedule():
    """dynamic(max 4, wait 0). A arrives at 0 and runs alone: prefill 0.1 s, n_out 3 -> 2 steps -> ends at 0.12.
    B (0.05) and C (0.06) arrive during A's batch: they cannot join, and start together at 0.12.
    Their batch: first token at 0.22; n_out 2 and 5 -> 4 steps -> ends at 0.26."""
    sim = batchsim.simulate([0.0, 0.05, 0.06], [10, 10, 10], [3, 2, 5], DynamicPolicy(4, 0.0), M)
    assert [b["members"] for b in sim["batches"]] == [[0], [1, 2]]
    assert sim["ttft"] == pytest.approx([0.1, 0.22 - 0.05, 0.22 - 0.06])
    assert sim["batches"][1]["end"] == pytest.approx(0.26)
    assert sim["tpot"] == pytest.approx([0.01, 0.01, 0.01])


def test_static_timeout_waits_for_company():
    """static(B=2, timeout 0.3 s): a lone request waits for the timeout (head-of-batch wait)."""
    sim = batchsim.simulate([0.0], [5], [1], StaticPolicy(2, 0.3), M)
    assert sim["ttft"] == pytest.approx([0.4]) and sim["tpot"] == [None]


def test_step_cost_depends_on_batch_and_context():
    m = batchsim.StepModel(p0=0.0, p_seq=0.0, p_tok=1e-4, s0=0.01, s_seq=0.001, s_ctx=1e-5)
    # two rows, prompts 10 and 20 -> L = 20: prefill = 1e-4 · 2 · 20 = 4 ms; steps at ctx 21, 22:
    # 0.01 + 0.002 + 2e-5 · 21 = 12.42 ms, then 12.44 ms
    sim = batchsim.simulate([0.0, 0.0], [10, 20], [3, 2], DynamicPolicy(2, 0.0), m)
    assert sim["ttft"] == pytest.approx([0.004, 0.004])
    assert sim["batches"][0]["end"] == pytest.approx(0.004 + 0.01242 + 0.01244)
    assert sim["tpot"][0] == pytest.approx((0.01242 + 0.01244) / 2) and sim["tpot"][1] == pytest.approx(0.01242)


def test_batch_of_one_equals_the_lindley_recursion():
    rng = random.Random(3)
    t, arr = 0.0, []
    for _ in range(200):
        t += rng.expovariate(4.0)
        arr.append(t)
    n_out = [rng.randint(1, 40) for _ in arr]
    sim = batchsim.simulate(arr, [50] * len(arr), n_out, DynamicPolicy(1, 0.0), M)
    svc = [0.1 + (n - 1) * 0.01 for n in n_out]
    ref = lindley(arr, svc, [0.1] * len(arr))
    assert sim["ttft"] == pytest.approx(ref["ttft"])
    assert sim["start"] == pytest.approx(ref["start"])


def test_fit_recovers_known_coefficients():
    true = batchsim.StepModel(p0=0.05, p_seq=0.002, p_tok=3e-5, s0=0.03, s_seq=0.0004, s_ctx=2e-7)
    pts = []
    for b, lmax in ((1, 200), (2, 220), (4, 240), (8, 260), (16, 270)):
        reps = [{"prompt_max": lmax, "prefill_s": true.prefill_s(b, lmax) + 1e-6 * k,
                 "step_s": [true.step_s(b, lmax + j + 1) for j in range(60)]} for k in range(3)]
        pts.append({"batch_size": b, "oom": False, "repeats": reps})
    m = batchsim.StepModel.fit({"exp_id": "e", "run_id": "r", "points": pts})
    assert (m.s0, m.s_seq, m.s_ctx) == pytest.approx((0.03, 0.0004, 2e-7), rel=1e-6)
    assert (m.p0, m.p_seq, m.p_tok) == pytest.approx((0.05, 0.002, 3e-5), rel=1e-3)


def test_judge_excludes_warmup():
    sim = {"ttft": [9.0, 0.1, 0.2], "tpot": [0.01, 0.02, None], "batches": [{"members": [0]}, {"members": [1, 2]}]}
    j = batchsim.judge(sim, metrics.TEXT_SLO, n_warmup=1)
    assert j["meets"] and j["ttft_p95_s"] == pytest.approx(metrics.percentile([0.1, 0.2], 95))
    assert j["mean_batch"] == 1.5


def test_parse_policy():
    s = batchsim.parse_policy("static:8:500")
    assert (s.kind, s.batch_size, s.timeout_ms) == ("static", 8, 500.0)
    d = batchsim.parse_policy("dynamic:16:0")
    assert (d.kind, d.max_batch, d.max_wait_ms) == ("dynamic", 16, 0.0)


def test_simulator_predicts_the_real_server_on_the_fake_model(tmp_path):
    """The fake batch model has an exact schedule, so the simulator, fed the run's real send times and output
    lengths, must reproduce the real O1 server's TTFT (the server adds only HTTP/asyncio overhead)."""
    from llmserve import config, runner
    from llmserve.analysis import aggregate
    from tests.test_hf_batched import _mini_repo

    root = _mini_repo(tmp_path)
    exp = config.load_experiment(root / "configs" / "experiments" / "b.yaml")
    rd, _ = runner.run_once(exp, repeat=0, log=lambda x: None)
    recs = sorted((r for r in aggregate.load_requests(rd) if r["status"] == "ok"), key=lambda r: r["t_send_ns"])
    t0 = recs[0]["t_send_ns"]
    arr = [(r["t_send_ns"] - t0) / 1e9 for r in recs]
    model = batchsim.StepModel.fake(config.load_backend(root / "configs/backends/b.yaml").fake)
    sim = batchsim.simulate(arr, [1] * len(recs), [r["n_out"] for r in recs], DynamicPolicy(8, 0.0), model)
    real = [metrics.ttft_s(r) for r in recs]
    p95_sim, p95_real = metrics.percentile(sim["ttft"], 95), metrics.percentile(real, 95)
    assert abs(p95_sim - p95_real) <= max(0.2 * p95_real, 0.03), (p95_sim, p95_real)
    assert abs(metrics.percentile(sim["ttft"], 50) - metrics.percentile(real, 50)) <= 0.03
    batches = [json.loads(x[6:]) for x in (rd / "server.log").read_text().splitlines() if x.startswith("batch {")]
    # same order of magnitude of batching (exact splits depend on sub-ms races between arrival and GPU-free)
    assert abs(len(sim["batches"]) - len(batches)) <= max(2, 0.25 * len(batches))


def test_fit_with_server_batches_adds_the_server_overhead():
    """Server rows switch on a constant step and prefill offset; batchbench alone fixes the GPU terms."""
    gpu = batchsim.StepModel(p0=0.05, p_seq=0.002, p_tok=3e-5, s0=0.03, s_seq=0.0004, s_ctx=2e-7)
    pts = []
    for b, lmax in ((1, 200), (2, 220), (4, 240), (8, 260), (16, 270)):
        reps = [{"prompt_max": lmax, "prefill_s": gpu.prefill_s(b, lmax),
                 "step_s": [gpu.step_s(b, lmax + j + 1) for j in range(60)]} for _ in range(3)]
        pts.append({"batch_size": b, "oom": False, "repeats": reps})
    bb = {"exp_id": "e", "run_id": "r", "points": pts}
    srv = [{"batch_size": b, "prompt_max": 230 + b, "decode_steps": 40 + 2 * b,
            "step_ms_p50": 1e3 * (gpu.step_s(b, 230 + b + (40 + 2 * b) / 2) + 0.004),
            "prefill_s": gpu.prefill_s(b, 230 + b) + 0.03} for b in (1, 2, 3, 4, 5, 6)]
    m = batchsim.StepModel.fit(bb, srv)
    assert (m.s0, m.s_seq, m.s_ctx) == pytest.approx((0.034, 0.0004, 2e-7), rel=1e-6)
    assert m.p0 == pytest.approx(0.08, rel=1e-6) and m.p_tok == pytest.approx(3e-5, rel=1e-6)
    assert "server overhead" in m.source
    assert batchsim.StepModel.fit(bb).s0 == pytest.approx(0.03, rel=1e-6)  # without server rows: GPU only
