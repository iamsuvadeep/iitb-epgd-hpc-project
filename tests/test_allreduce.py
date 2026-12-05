"""P7-AC1: all-reduce microbenchmark (NCCL on the 2 T4s; gloo on CPU here) and topology record.

Bus bandwidth follows the nccl-tests convention: algbw = bytes / time; busbw = algbw x 2(n-1)/n for all-reduce
(each byte crosses the link 2(n-1)/n times in a ring), so busbw is comparable with the link's own bandwidth."""

import json

import pytest

from llmserve.profiling import allreduce as ar
from tests.test_runner import repo  # noqa: F401 (fixture)


def test_size_grid_is_8k_to_64m_doubling():
    s = ar.size_grid()
    assert s[0] == 8 * 1024 and s[-1] == 64 * 2**20 and len(s) == 14
    assert all(b == 2 * a for a, b in zip(s, s[1:], strict=False))


def test_bandwidth_formulas():
    r = ar.bandwidths(size_bytes=2**20, seconds=1e-3, world=2)
    assert r["algbw_gbps"] == pytest.approx(2**20 / 1e-3 / 1e9)
    assert r["busbw_gbps"] == pytest.approx(r["algbw_gbps"] * 2 * (2 - 1) / 2)
    assert ar.bandwidths(size_bytes=2**20, seconds=1e-3, world=4)["busbw_gbps"] == pytest.approx(
        r["algbw_gbps"] * 1.5)


def test_parse_nccl_transports():
    log = ("x:1:1 NCCL INFO Channel 00/02 :    0   1\n"
           "x:1:1 NCCL INFO Channel 00 : 0[0] -> 1[1] via SHM/direct/direct\n"
           "x:1:1 NCCL INFO Channel 01 : 1[1] -> 0[0] via SHM/direct/direct\n"
           "x:1:1 NCCL INFO NCCL version 2.21.5+cuda12.4\n")
    p = ar.parse_nccl_log(log)
    assert p["transports"] == ["SHM/direct/direct"] and p["nccl_version"] == "2.21.5+cuda12.4"
    assert p["n_channels"] == 2


def test_gloo_benchmark_runs_two_ranks_on_cpu():
    res = ar.run_benchmark(world=2, backend="gloo", sizes=[8 * 1024, 64 * 1024], iters=3, repeats=3, warmup=1)
    assert [r["size_bytes"] for r in res["sizes"]] == [8 * 1024, 64 * 1024]
    for r in res["sizes"]:
        assert len(r["s_per_op"]["repeats"]) == 3
        assert r["busbw_gbps"]["median"] > 0 and r["s_per_op"]["median"] > 0
        assert r["correct"] is True  # the reduced tensor equals the sum of every rank's input


def test_run_allreduce_saves_a_run(repo):  # noqa: F811
    rd = ar.run_allreduce(repo, exp_id="it-allreduce", phase=7, backend="gloo", sizes=[8 * 1024], iters=2,
                          log=lambda s: None)
    out = json.loads((rd / "allreduce.json").read_text())
    assert out["world"] == 2 and out["backend"] == "gloo" and out["sizes"][0]["correct"]
    assert "topology" in out and "p2p" in out["topology"]
    meta = json.loads((rd / "meta.json").read_text())
    assert meta["config"]["kind"] == "allreduce"
    ar.validate_allreduce_dir(rd)
    # p7d: the first all-reduce run that completed was rejected by the merge tool and the committed-results test
    # ("no requests.jsonl"): the one dispatch must know this kind, like roofs, asrbench and batchbench
    from llmserve import schema

    assert schema.validate_any_run_dir(rd)[0] == "allreduce"


def test_a_crashed_rank_fails_fast_instead_of_waiting_for_the_queue_timeout():
    """p7b lost 30 GPU-min: both ranks died and the parent waited for the queue's 1800 s timeout. An unknown c10d
    backend makes both ranks die at once on every platform; the benchmark must raise within seconds.
    (p7d: the first version used ``nccl`` and relied on NCCL failing without CUDA, so it failed on the Kaggle T4s,
    where NCCL works: ``results/kaggle-logs/p7d-20261114T172941.log``.)"""
    import time

    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match="rank"):
        ar.run_benchmark(world=2, backend="no-such-backend", sizes=[8 * 1024], iters=1, repeats=3, warmup=0)
    assert time.perf_counter() - t0 < 60


def test_rank_timings_are_reduced_on_the_benchmark_device():
    """p7b: the per-rank timings were all-reduced in a CPU tensor over the NCCL group ("No backend type associated
    with device type cpu"). NCCL reduces CUDA tensors only; gloo (this test) reduces CPU tensors."""
    import torch

    assert ar.timing_device("nccl", torch.device("cuda:1")) == torch.device("cuda:1")
    assert ar.timing_device("gloo", torch.device("cpu")) == torch.device("cpu")
