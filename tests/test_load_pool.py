"""P6-AC0(a) (spec v1.6, ADR-013): text load pool, long traces from it, and the summary `drift` block."""

import json

import pytest

from llmserve.analysis import metrics
from llmserve.eval import quality
from llmserve.workload import fleurs, traces

# en_us TSV rows: id, file, raw, norm, chars, num_samples, gender
TEST_EN = (
    "10\ta.wav\tTen is joined.\tx\tx\t16000\tM\n"
    "10\tb.wav\tTen is joined.\tx\tx\t16000\tF\n"  # second recording: dropped by the first-row rule
    "11\tc.wav\tEleven has no Hindi.\tx\tx\t32000\tM\n"
    "12\td.wav\tTwelve is joined.\tx\tx\t16000\tM\n"
)
DEV_EN = (
    "1511\te.wav\tFew-shot one.\tx\tx\t16000\tM\n"  # few-shot id (configs/prompt.yaml): excluded
    "20\tf.wav\tTwenty from dev.\tx\tx\t16000\tM\n"
    "12\tg.wav\tTwelve is joined.\tx\tx\t16000\tM\n"  # id also in test: kept once, as the test row
)
TRAIN_EN = (
    "31\th.wav\tThirty-one from train.\tx\tx\t16000\tM\n"
    "30\ti.wav\tThirty from train.\tx\tx\t16000\tM\n"
    "32\tj.wav\tTwenty from dev.\tx\tx\t16000\tM\n"  # a different id with the same text as dev 20: dropped
)
TEST_MANIFEST = [
    {"sample_id": "test-000000", "fleurs_id": 10, "split": "test", "en_text": "Ten is joined.", "hi_ref": "दस।",
     "audio_path": "data/audio/test/a.wav", "audio_seconds": 1.0, "en_words": 3},
    {"sample_id": "test-000001", "fleurs_id": 12, "split": "test", "en_text": "Twelve is joined.",
     "hi_ref": "बारह।", "audio_path": "data/audio/test/d.wav", "audio_seconds": 1.0, "en_words": 3},
]


@pytest.fixture
def pool_inputs(tmp_path):
    paths = {}
    for split, text in (("test", TEST_EN), ("dev", DEV_EN), ("train", TRAIN_EN)):
        p = tmp_path / f"{split}.tsv"
        p.write_text(text, encoding="utf-8")
        paths[split] = p
    mp = fleurs.manifest_path(tmp_path, "test")
    mp.parent.mkdir(parents=True)
    mp.write_bytes(fleurs.manifest_bytes(TEST_MANIFEST))
    return tmp_path, paths


def _build(root, paths):
    return fleurs.build_load_pool(root, few_shot_ids={1511}, tsv_paths=paths)


def test_pool_rows_ids_and_exclusions(pool_inputs):
    root, paths = pool_inputs
    stats = _build(root, paths)
    rows = fleurs.load_manifest(root / stats["manifest_path"])
    by_fid = {r["fleurs_id"]: r for r in rows}
    assert sorted(by_fid) == [10, 11, 12, 20, 30, 31]  # 1511 few-shot, 32 duplicate text
    # joined test rows: unchanged sample_id, hi_ref and audio path (the test IDs are unchanged, ARCH 3.1)
    assert by_fid[10] == TEST_MANIFEST[0]
    assert by_fid[12] == TEST_MANIFEST[1]
    # every other row is load-only: hi_ref null, no audio, sample_id keeps its source split
    assert by_fid[11]["sample_id"] == "test-load-000000" and by_fid[11]["hi_ref"] is None
    assert by_fid[11]["audio_path"] is None and by_fid[11]["audio_seconds"] == 2.0
    assert by_fid[20]["sample_id"] == "dev-load-000000" and by_fid[20]["split"] == "dev"
    assert [by_fid[30]["sample_id"], by_fid[31]["sample_id"]] == ["train-load-000000", "train-load-000001"]
    assert len({r["sample_id"] for r in rows}) == len(rows)
    assert len({r["en_text"] for r in rows}) == len(rows)  # no prompt can repeat within a pool trace
    c = stats["counts"]
    assert c["per_split"]["test"] == {"tsv_rows": 4, "unique_ids": 2 + 1, "kept": 3, "with_hi_ref": 2}
    assert c["per_split"]["dev"]["kept"] == 1 and c["per_split"]["train"]["kept"] == 2
    assert c["few_shot_excluded"] == [1511]
    assert c["ids_in_earlier_split"] == 1  # id 12 in dev
    assert c["duplicate_text_dropped"] == 1  # id 32
    assert (c["total"], c["with_hi_ref"], c["load_only"]) == (6, 2, 4)


def test_pool_rebuild_identical(pool_inputs, tmp_path):
    root, paths = pool_inputs
    a = _build(root, paths)
    data_a = (root / a["manifest_path"]).read_bytes()
    b = _build(root, paths)
    assert a["manifest_sha256"] == b["manifest_sha256"] == fleurs.sha256_bytes(data_a)


def test_pool_needs_test_manifest(tmp_path, pool_inputs):
    _, paths = pool_inputs
    with pytest.raises(FileNotFoundError):
        fleurs.build_load_pool(tmp_path / "empty", few_shot_ids={1511}, tsv_paths=paths)


def test_representativeness_check():
    test = {"mean": 234.86, "p50": 233.0, "p95": 252.0}
    ok = fleurs.representativeness(pool={"mean": 250.0, "p50": 248.0, "p95": 280.0}, test=test)
    assert ok["pass"] is True and ok["mean_rel_diff"] == pytest.approx(250.0 / 234.86 - 1)
    bad = fleurs.representativeness(pool={"mean": 260.0, "p50": 255.0, "p95": 300.0}, test=test)
    assert bad["pass"] is False and bad["tolerance_rel"] == 0.10


# --- long traces --------------------------------------------------------------------------------------------

def _manifest(prefix, n, hi=True):
    return [{"sample_id": f"{prefix}-{k:06d}", "fleurs_id": k, "en_text": f"s{prefix}{k}",
             "hi_ref": "x" if hi else None} for k in range(n)]


def test_text_trace_source_rule():
    assert traces.text_trace_source(265) == "test"
    assert traces.text_trace_source(266) == "load"
    with pytest.raises(ValueError, match="CR"):
        traces.trace_source("speech", 266)
    assert traces.trace_source("speech", 265) == "test"


def test_long_trace_from_pool_has_no_repeats():
    pool = _manifest("train-load", 900, hi=False) + _manifest("test", 265)
    h, rows = traces.make_trace(pool, "f" * 64, "text", 15.0, 900, 1)
    ids = [r["sample_id"] for r in rows]
    assert len(ids) == len(set(ids)) == 900
    assert h["n_requests"] == 900 and h["manifest_sha256"] == "f" * 64
    with pytest.raises(ValueError, match="without replacement"):
        traces.make_trace(pool, "f" * 64, "text", 15.0, 1166, 1)


def test_window_trace_length():
    # SPEC 7.1 v1.6: n_measured >= max(200, ceil(60 * rate)); n = measured + warm-up (max(20, ceil(10 % of n)))
    for rate in (0.5, 3.0, 5.0, 12.0, 18.0, 20.0):
        n = traces.window_trace_length(rate, window_s=60.0, min_measured=200)
        need = max(200, -(-60 * rate // 1))
        assert n - metrics.warmup_count(n) >= need
        assert (n - 1) - metrics.warmup_count(n - 1) < need  # the smallest such n
    assert traces.window_trace_length(5.0) == 334  # 300 measured + 34 warm-up


# --- drift (ARCH 3.2 v1.6) -----------------------------------------------------------------------------------

def _rec(i, send_s, ttft, tpot, n_out=11):
    t0 = int(send_s * 1e9)
    first = t0 + int(ttft * 1e9)
    last = first + int(tpot * (n_out - 1) * 1e9)
    return {"i": i, "sample_id": f"s{i}", "t_sched_ns": t0, "t_send_ns": t0, "t_first_ns": first,
            "t_last_ns": last, "chunk_times_ns": [first, last], "n_out": n_out, "finish_reason": "stop",
            "status": "ok", "error": None, "output_text": "x", "t_asr_ms": None, "warmup": False}


def test_drift_halves_by_send_time():
    # 20 warm-up + 40 measured; the second half (by send time) is slower. Records given out of send order.
    recs = [_rec(i, i * 0.1, 0.5, 0.04) for i in range(20)]
    recs += [_rec(20 + k, 2.0 + k * 0.1, 0.2 if k < 20 else 0.4, 0.05 if k < 20 else 0.09) for k in range(40)]
    recs = list(reversed(recs))
    d = metrics.drift(metrics.mark_warmup(recs, 60))
    assert d["first_half"]["n"] == 20 and d["second_half"]["n"] == 20
    assert d["first_half"]["ttft_p95_s"] == pytest.approx(0.2)
    assert d["second_half"]["ttft_p95_s"] == pytest.approx(0.4)
    assert d["first_half"]["tpot_p95_s"] == pytest.approx(0.05, abs=1e-6)
    assert d["second_half"]["tpot_p95_s"] == pytest.approx(0.09, abs=1e-6)
    s = metrics.summarize(recs, n_total=60, slo=metrics.TEXT_SLO, run_id="r", exp_id="e")
    assert s["drift"] == d
    from llmserve import schema

    schema.validate_summary(s)  # drift is part of the schema
    old = {k: v for k, v in s.items() if k != "drift"}
    schema.validate_summary(old)  # optional for pre-v1.6 runs


def test_test_subset_output_length():
    recs = [_rec(i, i * 0.1, 0.2, 0.05, n_out=10 if i % 2 else 30) for i in range(60)]
    for r in recs:
        r["sample_id"] = f"test-{r['i']:06d}" if r["i"] % 2 else f"train-load-{r['i']:06d}"
    s = metrics.summarize(recs, n_total=60, slo=metrics.TEXT_SLO, run_id="r", exp_id="e")
    assert s["output_len"]["mean"] == pytest.approx(20.0)
    sub = s["test_subset"]
    assert sub["n"] == 20 and sub["output_len"]["mean"] == pytest.approx(10.0)
    assert sub["cap_hit"]["rate"] == 0.0


def test_quality_scores_only_rows_with_a_reference():
    manifest = {"test-000000": {"hi_ref": "नमस्ते दुनिया", "en_text": "a"},
                "train-load-000000": {"hi_ref": None, "en_text": "b"}}
    recs = [{"i": 0, "sample_id": "test-000000", "status": "ok", "output_text": "नमस्ते दुनिया", "warmup": False},
            {"i": 1, "sample_id": "train-load-000000", "status": "ok", "output_text": "zzz", "warmup": False}]
    q = quality.score_run(recs, manifest)
    assert q["n_scored"] == 1 and q["n_load_only"] == 1
    assert q["all"]["chrf_pp"] == pytest.approx(100.0)


def test_pool_stats_file_roundtrip(pool_inputs):
    root, paths = pool_inputs
    stats = _build(root, paths)
    on_disk = json.loads(fleurs.stats_path(root, "load").read_text())
    assert on_disk == stats
    assert fleurs.manifest_path(root, "load").name == "fleurs_en_load.jsonl"
    assert fleurs.stats_path(root, "load").name == "fleurs_en_load.stats.json"


def test_max_window_rate_for_speech():
    assert traces.max_window_rate(265) == 3.96
    assert traces.window_trace_length(3.96) <= 265 < traces.window_trace_length(3.97)
