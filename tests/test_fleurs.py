"""FLEURS manifest building (P1-AC2) on tiny local TSV fixtures (no download)."""

import io
import json
import tarfile

import pytest

from llmserve.workload import fleurs

EN = (
    "3\ta.wav\tThird sentence.\tthird sentence\tt h\t32000\tMALE\n"
    "1\tb.wav\tFirst \"quoted\" one.\tfirst quoted one\tf i\t16000\tFEMALE\n"
    "1\tc.wav\tFirst \"quoted\" one.\tfirst quoted one\tf i\t24000\tMALE\n"  # 2nd recording of id 1: dropped
    "2\td.wav\tSecond, here.\tsecond here\ts e\t48000\tMALE\n"
    "5\te.wav\tFifth.\tfifth\tf\t8000\tMALE\n"
)
HI = (
    "1\tx.wav\tपहला।\tपहला\tप\t16000\tMALE\n"
    "2\ty.wav\tदूसरा।\tदूसरा\tद\t16000\tMALE\n"
    "2\tz.wav\tदूसरा वाक्य।\tदूसरा वाक्य\tद\t16000\tMALE\n"  # differing transcription for id 2
    "4\tw.wav\tचौथा।\tचौथा\tच\t16000\tMALE\n"
)


@pytest.fixture
def tsvs(tmp_path):
    (tmp_path / "en.tsv").write_text(EN, encoding="utf-8")
    (tmp_path / "hi.tsv").write_text(HI, encoding="utf-8")
    return {"en_us": tmp_path / "en.tsv", "hi_in": tmp_path / "hi.tsv"}


def test_join_rule_and_dropped_counts(tmp_path, tsvs):
    stats = fleurs.build("test", tmp_path, tsvs)
    rows = fleurs.load_manifest(tmp_path / stats["manifest_path"])
    # inner join on id -> {1, 2}, sorted by FLEURS id
    assert [r["fleurs_id"] for r in rows] == [1, 2]
    assert [r["sample_id"] for r in rows] == ["test-000000", "test-000001"]
    first = rows[0]
    # first English recording by row order (b.wav, 16000 samples = 1.0 s), quotes preserved
    assert first["en_text"] == 'First "quoted" one.'
    assert first["audio_path"] == "data/audio/test/b.wav"
    assert first["audio_seconds"] == 1.0
    assert first["en_words"] == 3
    assert first["hi_ref"] == "पहला।"
    assert rows[1]["hi_ref"] == "दूसरा।"  # first hi row for id 2
    assert set(first) == {"sample_id", "fleurs_id", "split", "en_text", "hi_ref", "audio_path",
                          "audio_seconds", "en_words"}  # ARCH §3.1 fields exactly
    c = stats["counts"]
    assert (c["en_rows"], c["en_unique_ids"], c["hi_rows"], c["hi_unique_ids"], c["joined"]) == (5, 4, 4, 3, 2)
    assert c["dropped"] == {"en_extra_recordings": 1, "en_ids_without_hi": 2, "hi_ids_without_en": 1,
                            "hi_extra_recordings": 1}
    assert c["hi_ids_with_differing_transcriptions"] == 1


def test_stats_contents(tmp_path, tsvs):
    stats = fleurs.build("test", tmp_path, tsvs)
    on_disk = json.loads((tmp_path / "results/workload/fleurs_en_hi_test.stats.json").read_text())
    assert on_disk == stats
    assert stats["source"]["revision"] == fleurs.FLEURS_REVISION
    assert "datasets` loading script is not used" in stats["source"]["loading_method"]
    assert stats["manifest_sha256"] == fleurs.sha256_file(tmp_path / stats["manifest_path"])
    w = stats["lengths"]["en_words"]  # en_words of joined rows: 3, 2
    assert (w["min"], w["p50"], w["max"]) == (2.0, 2.5, 3.0)
    assert {"p90", "p95", "p99", "mean"} <= set(w)


def test_rebuild_is_byte_identical(tmp_path, tsvs):
    a = fleurs.build("test", tmp_path / "a", tsvs)
    b = fleurs.build("test", tmp_path / "b", tsvs)
    assert a["manifest_sha256"] == b["manifest_sha256"]
    assert (tmp_path / "a/results/workload/fleurs_en_hi_test.stats.json").read_bytes() == \
        (tmp_path / "b/results/workload/fleurs_en_hi_test.stats.json").read_bytes()


def test_malformed_tsv_rejected():
    with pytest.raises(ValueError, match="expected 7 fields"):
        fleurs.parse_tsv(["1\ta.wav\tonly three\n"])


def test_bad_split_rejected(tmp_path, tsvs):
    with pytest.raises(ValueError):
        fleurs.build("train", tmp_path, tsvs)


def test_extract_audio_from_tar(tmp_path, tsvs):
    stats = fleurs.build("test", tmp_path, tsvs)
    rows = fleurs.load_manifest(tmp_path / stats["manifest_path"])
    tar_path = tmp_path / "audio.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for name in ("test/b.wav", "test/d.wav", "test/unused.wav"):
            data = name.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    assert fleurs.extract_audio("test", tmp_path, rows, tar_path) == 2
    assert (tmp_path / "data/audio/test/b.wav").read_bytes() == b"test/b.wav"
    assert not (tmp_path / "data/audio/test/unused.wav").exists()
