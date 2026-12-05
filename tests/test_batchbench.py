"""Offline batch-size lever (P4-AC2) with the fake batch model: run directory, derived quantities, OOM handling."""

import json

import pytest

from llmserve import cli
from llmserve.profiling import batchbench
from tests.test_hf_batched import _mini_repo


def test_batchbench_run_dir_with_fake_model(tmp_path, monkeypatch):
    root = _mini_repo(tmp_path)  # fake timing: prefill 20 ms, step 5 + 0.5 B ms, hash lengths 2..8
    monkeypatch.chdir(root)
    assert cli.main(["batchbench", "--backend", "configs/backends/b.yaml", "--exp-id", "it-bb", "--sizes", "1", "2",
                     "4", "8", "--max-tokens", "256"]) == 0
    (rd,) = [p for p in (root / "results" / "it-bb").iterdir() if p.is_dir()]
    r = batchbench.validate_batchbench_dir(rd)
    assert [p["batch_size"] for p in r["points"]] == [1, 2, 4, 8] and r["oom_at"] is None
    p1, p8 = r["points"][0], r["points"][-1]
    assert all(len(p["repeats"]) == 3 and p["outputs_identical_across_repeats"] for p in r["points"])
    # the fake step time is 5 + 0.5 B ms: B = 8 -> 9 ms, B = 1 -> 5.5 ms; decode tok/s = B / step
    assert p8["step_full_ms"]["median"] == pytest.approx(9.0, rel=0.25)
    assert p8["speedup_decode_vs_b1"] == pytest.approx(8 * 5.5 / 9.0, rel=0.25)
    assert p1["waste_frac"] == 0.0 and 0 <= p8["waste_frac"] < 1
    assert len(r["sample_ids"]) == 8 and len(set(r["sample_ids"])) == 8
    meta = json.loads((rd / "meta.json").read_text())
    assert meta["config"]["kind"] == "batchbench" and meta["config"]["repeats"] == 3


class OomAt:
    """Stub runner: fails like CUDA from batch size ``b_oom`` on."""

    def __init__(self, b_oom):
        self.b_oom = b_oom

    def generate(self, msgs, max_tokens, **kw):
        if len(msgs) >= self.b_oom:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        b = len(msgs)
        return {"prompt_lens": [10] * b, "gen_lens": [5] * b, "finish": ["stop"] * b, "prefill_s": 0.01,
                "step_s": [0.01 * (1 + b / 100)] * 4}


def test_oom_is_recorded_and_stops_the_lever():
    r = batchbench.bench(OomAt(16), [[{"role": "user", "content": "x"}]] * 64, [1, 2, 4, 8, 16, 32, 64],
                         log=lambda s: None)
    assert r["oom_at"] == 16 and [p["batch_size"] for p in r["points"]] == [1, 2, 4, 8, 16]
    assert r["points"][-1]["oom"] is True and "out of memory" in r["points"][-1]["error"]
    with pytest.raises(ValueError):
        batchbench.bench(OomAt(99), [[{"role": "user", "content": "x"}]] * 4, [1, 2], repeats=2)
    with pytest.raises(RuntimeError, match="boom"):  # other errors are not swallowed
        class Bad(OomAt):
            def generate(self, msgs, max_tokens, **kw):
                raise RuntimeError("boom")

        batchbench.bench(Bad(1), [[{"role": "user", "content": "x"}]] * 4, [1])
