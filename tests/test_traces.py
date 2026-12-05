"""Arrival traces (P1-AC4, ARCH §3.2)."""

import json

import numpy as np
import pytest

from llmserve import schema
from llmserve.workload import traces

MANIFEST = [{"sample_id": f"test-{k:06d}"} for k in range(50)]
BIG = [{"sample_id": f"test-{k:06d}"} for k in range(2000)]  # synthetic: n = 2000 needs >= 2000 distinct samples
SHA = "ab" * 32


def gen(**kw):
    args = {"manifest": BIG, "manifest_sha256": SHA, "mode": "text", "rate_rps": 0.5, "n": 2000, "seed": 1}
    args.update(kw)
    return traces.make_trace(**args)


@pytest.mark.parametrize("seed", [1, 2, 3, 42, 1234])
@pytest.mark.parametrize("rate", [0.05, 0.5, 4.0])
def test_mean_interarrival_within_10_percent(seed, rate):
    # Exponential gaps with mean 1/rate. For n = 2000 the sample mean has a relative std of 1/sqrt(2000) = 2.2 %,
    # so +-10 % is a 4.5-sigma band: a correct generator passes for any seed.
    _, rows = gen(rate_rps=rate, seed=seed)
    t = np.array([r["t_offset_s"] for r in rows])
    gaps = np.diff(np.concatenate([[0.0], t]))
    assert len(rows) == 2000
    assert gaps.mean() == pytest.approx(1 / rate, rel=0.10)
    assert np.all(gaps >= 0) and np.all(np.diff(t) >= 0)  # offsets non-decreasing


def test_same_seed_same_trace_different_seed_different_trace():
    h1, r1 = gen(seed=7)
    h2, r2 = gen(seed=7)
    _, r3 = gen(seed=8)
    assert r1 == r2
    assert {k: v for k, v in h1.items() if k != "created"} == {k: v for k, v in h2.items() if k != "created"}
    assert r1 != r3


def test_no_duplicate_sample_id_without_replacement():
    # Spec v1.1 (ADR-008, ARCH 3.2): a trace is a seeded permutation of the manifest, so no sample repeats.
    for seed in range(20):
        _, rows = gen(manifest=MANIFEST, n=50, seed=seed)
        ids = [r["sample_id"] for r in rows]
        assert len(ids) == len(set(ids)) == 50
        assert set(ids) == {m["sample_id"] for m in MANIFEST}  # n = manifest size: every sample exactly once
    _, rows = gen(manifest=MANIFEST, n=30, seed=3)
    assert len({r["sample_id"] for r in rows}) == 30


def test_refuses_n_larger_than_manifest():
    with pytest.raises(ValueError, match="without replacement"):
        gen(manifest=MANIFEST, n=51)


def test_same_seed_same_sample_order_at_every_rate():
    # Common random numbers: the sample permutation depends on the seed only, so traces at different rates
    # (a capacity sweep) carry the same requests in the same order; only the gaps scale.
    _, a = gen(manifest=MANIFEST, n=40, rate_rps=0.5, seed=5)
    _, b = gen(manifest=MANIFEST, n=40, rate_rps=4.0, seed=5)
    assert [r["sample_id"] for r in a] == [r["sample_id"] for r in b]
    assert [r["t_offset_s"] / 8 for r in a] == pytest.approx([r["t_offset_s"] for r in b])


def test_header_and_rows_match_schema():
    h, rows = gen(n=10)
    schema.TraceHeader.model_validate(h)
    for r in rows:
        schema.TraceRow.model_validate(r)
    assert [r["i"] for r in rows] == list(range(10))
    assert h["n_requests"] == 10 and h["rate_rps"] == 0.5 and h["seed"] == 1 and h["manifest_sha256"] == SHA
    assert h["trace_id"] == traces.trace_id("text", 0.5, 10, 1, SHA)


def test_write_and_load_roundtrip(tmp_path):
    h, rows = gen(n=25)
    p = traces.write_trace(tmp_path, h, rows)
    assert p.name == f"{h['trace_id']}.jsonl"
    lines = p.read_text().splitlines()
    assert json.loads(lines[0]) == h and len(lines) == 26
    h2, rows2 = traces.load_trace(p)
    assert h2 == h and rows2 == rows


def test_rewrite_same_content_is_idempotent_but_conflict_is_refused(tmp_path):
    h, rows = gen(n=25)
    p = traces.write_trace(tmp_path, h, rows)
    before = p.read_bytes()
    h_again, rows_again = gen(n=25)  # new "created" timestamp, same body
    assert traces.write_trace(tmp_path, h_again, rows_again) == p
    assert p.read_bytes() == before  # the saved trace is never rewritten
    rows_bad = [{**r, "t_offset_s": r["t_offset_s"] + 1} for r in rows]
    with pytest.raises(FileExistsError):
        traces.write_trace(tmp_path, h, rows_bad)


def test_load_rejects_inconsistent_trace(tmp_path):
    h, rows = gen(n=5)
    p = tmp_path / "bad.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in [{**h, "n_requests": 6}, *rows]) + "\n")
    with pytest.raises(ValueError, match="n_requests"):
        traces.load_trace(p)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        gen(rate_rps=0)
    with pytest.raises(ValueError):
        gen(n=0)
    with pytest.raises(ValueError):
        gen(mode="video")
    with pytest.raises(ValueError):
        gen(manifest=[])


def test_load_rejects_trace_with_repeated_sample(tmp_path):
    h, rows = gen(manifest=MANIFEST, n=5)
    rows[3] = {**rows[3], "sample_id": rows[1]["sample_id"]}
    p = tmp_path / "rep.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in [h, *rows]) + "\n")
    with pytest.raises(ValueError, match="repeated sample_id"):
        traces.load_trace(p)
