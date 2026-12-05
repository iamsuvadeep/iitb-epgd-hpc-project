"""Build FLEURS English->Hindi manifests (SPEC §4.1, ARCH §3.1).

Loading method (ARCH §8 risk): ``google/fleurs`` ships a ``datasets`` loading script that recent ``datasets``
versions refuse to run. We avoid ``datasets`` entirely: the repo also stores, per language and split, a plain TSV
(``data/<lang>/<split>.tsv``) and an audio tarball (``data/<lang>/audio/<split>.tar.gz``). We download the TSVs with
``huggingface_hub.hf_hub_download`` at a **pinned commit** (``FLEURS_REVISION``), so a rebuild sees identical bytes.

TSV columns (no header, tab-separated, 7 fields):
``id, file_name, raw_transcription, transcription, char-level transcription, num_samples, gender``.
``num_samples`` is at 16 kHz, so ``audio_seconds = num_samples / 16000`` needs no audio download.

Join rule (SPEC §4.1): inner join on ``id`` within a split. English: the first row per id by row order (FLEURS has
several recordings per sentence). Hindi reference: ``raw_transcription`` of the first hi_in row with that id.
Manifest rows are sorted by FLEURS id; ``sample_id = <split>-<rank:06d>``.
"""

from __future__ import annotations

import hashlib
import json
import tarfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FLEURS_REPO = "google/fleurs"
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"  # main @ 2026-11-09
SRC_LANG, TGT_LANG = "en_us", "hi_in"
SAMPLE_RATE = 16_000
SPLITS = ("dev", "test")
TSV_FIELDS = ("id", "file_name", "raw_transcription", "transcription", "chars", "num_samples", "gender")
LOADING_METHOD = (
    f"raw TSV files data/<lang>/<split>.tsv from the Hugging Face dataset repo {FLEURS_REPO} at pinned revision "
    f"{FLEURS_REVISION}, fetched with huggingface_hub.hf_hub_download; the `datasets` loading script is not used "
    "(ARCH §8). audio_seconds = num_samples / 16000 from the TSV."
)


@dataclass(frozen=True)
class FleursRow:
    id: int
    file_name: str
    raw_transcription: str
    num_samples: int
    row_index: int


def parse_tsv(lines: Iterable[str]) -> list[FleursRow]:
    rows = []
    for idx, line in enumerate(lines):
        line = line.rstrip("\n")
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) != len(TSV_FIELDS):
            raise ValueError(f"TSV line {idx + 1}: expected {len(TSV_FIELDS)} fields, got {len(parts)}")
        f = dict(zip(TSV_FIELDS, parts, strict=True))
        rows.append(FleursRow(int(f["id"]), f["file_name"], f["raw_transcription"], int(f["num_samples"]), idx))
    return rows


def join_en_hi(en: list[FleursRow], hi: list[FleursRow], split: str) -> tuple[list[dict], dict]:
    """Inner join on FLEURS id. Returns (manifest rows, counts/dropped stats)."""
    first_en: dict[int, FleursRow] = {}
    for r in en:
        first_en.setdefault(r.id, r)
    first_hi: dict[int, FleursRow] = {}
    hi_text_variants: dict[int, set[str]] = {}
    for r in hi:
        first_hi.setdefault(r.id, r)
        hi_text_variants.setdefault(r.id, set()).add(r.raw_transcription)

    ids = sorted(first_en.keys() & first_hi.keys())
    rows = []
    for k, fid in enumerate(ids):
        e = first_en[fid]
        rows.append({
            "sample_id": f"{split}-{k:06d}",
            "fleurs_id": fid,
            "split": split,
            "en_text": e.raw_transcription,
            "hi_ref": first_hi[fid].raw_transcription,
            "audio_path": f"data/audio/{split}/{e.file_name}",
            "audio_seconds": round(e.num_samples / SAMPLE_RATE, 4),
            "en_words": len(e.raw_transcription.split()),
        })
    counts = {
        "en_rows": len(en),
        "en_unique_ids": len(first_en),
        "hi_rows": len(hi),
        "hi_unique_ids": len(first_hi),
        "joined": len(rows),
        "dropped": {
            "en_extra_recordings": len(en) - len(first_en),
            "en_ids_without_hi": len(first_en.keys() - first_hi.keys()),
            "hi_ids_without_en": len(first_hi.keys() - first_en.keys()),
            "hi_extra_recordings": len(hi) - len(first_hi),
        },
        "hi_ids_with_differing_transcriptions": sum(
            1 for fid in ids if len(hi_text_variants[fid]) > 1),
    }
    return rows, counts


def dist(values: list[float]) -> dict:
    """Length distribution: min, percentiles (linear interpolation), max, mean."""
    a = np.asarray(values, dtype=float)
    if a.size == 0:
        return {"n": 0}
    out = {"n": int(a.size), "min": float(a.min())}
    for q in (50, 90, 95, 99):
        out[f"p{q}"] = round(float(np.percentile(a, q)), 4)
    out["max"] = float(a.max())
    out["mean"] = round(float(a.mean()), 4)
    return out


def manifest_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str | Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


LOAD = "load"  # the text load pool (SPEC 4.1 v1.6): data/manifests/fleurs_en_load.jsonl (ARCH 3.1)


def _stem(split: str) -> str:
    return "fleurs_en_load" if split == LOAD else f"fleurs_en_hi_{split}"


def manifest_path(root: Path, split: str) -> Path:
    return root / "data" / "manifests" / f"{_stem(split)}.jsonl"


def stats_path(root: Path, split: str) -> Path:
    return root / "results" / "workload" / f"{_stem(split)}.stats.json"


def manifest_for_sha(root: Path, sha: str, splits: tuple[str, ...] = ("test", LOAD)) -> Path:
    """The manifest file (``test`` or the load pool) whose content sha256 is ``sha``: a trace names its manifest by
    hash (ARCH 3.2), and a long text trace names the pool."""
    for split in splits:
        p = manifest_path(root, split)
        if p.exists() and sha256_file(p) == sha:
            return p
    raise ValueError(f"no manifest among {splits} has sha256 {sha[:12]}…; build it with `llmserve build-workload`")


def load_manifest(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def download_tsv(lang: str, split: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(FLEURS_REPO, f"data/{lang}/{split}.tsv", repo_type="dataset",
                                revision=FLEURS_REVISION))


def build(split: str, root: Path, tsv_paths: dict[str, Path] | None = None) -> dict:
    """Write the manifest and its stats file; return the stats dict.

    ``tsv_paths`` (``{"en_us": path, "hi_in": path}``) lets tests use local fixtures instead of downloading.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    tsv_paths = tsv_paths or {lang: download_tsv(lang, split) for lang in (SRC_LANG, TGT_LANG)}
    parsed = {}
    for lang in (SRC_LANG, TGT_LANG):
        with open(tsv_paths[lang], encoding="utf-8") as f:
            parsed[lang] = parse_tsv(f)
    rows, counts = join_en_hi(parsed[SRC_LANG], parsed[TGT_LANG], split)

    data = manifest_bytes(rows)
    mpath = manifest_path(root, split)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_bytes(data)

    stats = {
        "split": split,
        "manifest_path": str(mpath.relative_to(root)),
        "manifest_sha256": sha256_bytes(data),
        "source": {
            "repo": FLEURS_REPO,
            "revision": FLEURS_REVISION,
            "loading_method": LOADING_METHOD,
            "files": {lang: {"path": f"data/{lang}/{split}.tsv", "sha256": sha256_file(tsv_paths[lang])}
                      for lang in (SRC_LANG, TGT_LANG)},
            "join_rule": "inner join on FLEURS id; first en_us row per id by row order; "
                         "reference = hi_in raw_transcription of the first hi_in row per id",
        },
        "counts": counts,
        "lengths": {
            "en_words": dist([r["en_words"] for r in rows]),
            "en_chars": dist([len(r["en_text"]) for r in rows]),
            "hi_ref_chars": dist([len(r["hi_ref"]) for r in rows]),
            "audio_seconds": dist([r["audio_seconds"] for r in rows]),
        },
    }
    write_stats(root, split, stats)
    return stats


def write_stats(root: Path, split: str, stats: dict) -> Path:
    p = stats_path(root, split)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def read_stats(root: Path, split: str) -> dict:
    return json.loads(stats_path(root, split).read_text(encoding="utf-8"))


def extract_audio(split: str, root: Path, rows: list[dict], tar_path: Path | None = None) -> int:
    """Extract the English audio files referenced by the manifest into data/audio/<split>/ (needed from P6).

    Returns the number of files written. Members are matched by basename; nothing outside data/audio is written.
    """
    if tar_path is None:
        from huggingface_hub import hf_hub_download

        tar_path = Path(hf_hub_download(FLEURS_REPO, f"data/{SRC_LANG}/audio/{split}.tar.gz", repo_type="dataset",
                                        revision=FLEURS_REVISION))
    wanted = {Path(r["audio_path"]).name for r in rows}
    out_dir = root / "data" / "audio" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf:
            name = Path(m.name).name
            if m.isfile() and name in wanted:
                src = tf.extractfile(m)
                assert src is not None
                (out_dir / name).write_bytes(src.read())
                n += 1
    missing = len(wanted) - n
    if missing:
        raise RuntimeError(f"{missing} audio files referenced by the manifest were not found in {tar_path}")
    return n


# --- text load pool (SPEC 4.1 v1.6, ADR-013; ARCH 3.1) -----------------------------------------------------------

POOL_SPLITS = ("test", "dev", "train")  # precedence: an id seen in an earlier split keeps that split's row
POOL_TOLERANCE_REL = 0.10  # SPEC 4.1: pool mean prompt tokens within +-10 % of the test manifest's


def build_load_pool(root: Path, few_shot_ids: set[int], tsv_paths: dict[str, Path] | None = None) -> dict:
    """Write ``data/manifests/fleurs_en_load.jsonl`` and its stats file; return the stats dict.

    Rules (SPEC 4.1 "Text load pool"):
    - every unique ``en_us`` sentence of train, dev and test: one row per FLEURS id, the first recording by row order
      (the manifest rule); few-shot ids excluded. Text only: no audio is downloaded.
    - The joined ``test`` samples are copied unchanged from the ``test`` manifest (same ``sample_id``, ``hi_ref``,
      audio path), so quality stays on the test references. Every other row is load-only: ``hi_ref`` and
      ``audio_path`` null, ``sample_id = <split>-load-<rank>`` (rank by FLEURS id within the split).
    - An id that appears in an earlier split of ``POOL_SPLITS`` is kept once, from that split. A row whose English
      text equals an already kept row's (a different id with the same sentence) is dropped, so a pool trace can
      never repeat a prompt (SPEC 7.1 "No repeated prompts").
    ``tsv_paths`` (``{split: en_us tsv}``) lets tests use fixtures instead of downloading.
    """
    test_file = manifest_path(root, "test")
    if not test_file.exists():
        raise FileNotFoundError(f"{test_file} missing: build the test manifest first (the pool copies its rows)")
    test_rows = load_manifest(test_file)
    test_by_fid = {r["fleurs_id"]: r for r in test_rows}
    tsv_paths = tsv_paths or {sp: download_tsv(SRC_LANG, sp) for sp in POOL_SPLITS}

    rows: list[dict] = []
    seen_ids: set[int] = set()
    seen_text: set[str] = set()
    per_split: dict[str, dict] = {}
    excluded: set[int] = set()
    earlier = dup_text = 0
    for split in POOL_SPLITS:
        with open(tsv_paths[split], encoding="utf-8") as f:
            parsed = parse_tsv(f)
        first: dict[int, FleursRow] = {}
        for r in parsed:
            first.setdefault(r.id, r)
        kept = with_hi = rank = 0
        for fid in sorted(first):
            if fid in few_shot_ids:
                excluded.add(fid)
                continue
            if fid in seen_ids:
                earlier += 1
                continue
            e = first[fid]
            if split == "test" and fid in test_by_fid:
                row = dict(test_by_fid[fid])
                with_hi += 1
            else:
                row = {"sample_id": f"{split}-load-{rank:06d}", "fleurs_id": fid, "split": split,
                       "en_text": e.raw_transcription, "hi_ref": None, "audio_path": None,
                       "audio_seconds": round(e.num_samples / SAMPLE_RATE, 4),
                       "en_words": len(e.raw_transcription.split())}
                rank += 1
            if row["en_text"] in seen_text:
                dup_text += 1
                continue
            seen_ids.add(fid)
            seen_text.add(row["en_text"])
            rows.append(row)
            kept += 1
        per_split[split] = {"tsv_rows": len(parsed), "unique_ids": len(first), "kept": kept, "with_hi_ref": with_hi}
    missing_test = set(test_by_fid) - {r["fleurs_id"] for r in rows if r["hi_ref"] is not None}
    if missing_test:
        raise ValueError(f"{len(missing_test)} joined test samples are missing from the pool (ids "
                         f"{sorted(missing_test)[:5]}…): the test TSV and manifest disagree")

    data = manifest_bytes(rows)
    mpath = manifest_path(root, LOAD)
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_bytes(data)
    n_hi = sum(1 for r in rows if r["hi_ref"] is not None)
    stats = {
        "split": LOAD,
        "manifest_path": str(mpath.relative_to(root)),
        "manifest_sha256": sha256_bytes(data),
        "test_manifest_sha256": sha256_file(test_file),
        "source": {
            "repo": FLEURS_REPO,
            "revision": FLEURS_REVISION,
            "loading_method": LOADING_METHOD,
            "files": {sp: {"path": f"data/{SRC_LANG}/{sp}.tsv", "sha256": sha256_file(tsv_paths[sp])}
                      for sp in POOL_SPLITS},
            "rule": "SPEC 4.1 v1.6 text load pool: every unique en_us sentence (first row per FLEURS id) of "
                    "test, dev, train (that precedence for ids in several splits), few-shot ids excluded, rows "
                    "whose English text repeats an earlier row dropped; joined test samples copied from the test "
                    "manifest (hi_ref kept), all other rows load-only (hi_ref null, no audio)",
        },
        "counts": {"per_split": per_split, "few_shot_excluded": sorted(excluded), "ids_in_earlier_split": earlier,
                   "duplicate_text_dropped": dup_text, "total": len(rows), "with_hi_ref": n_hi,
                   "load_only": len(rows) - n_hi},
        "lengths": {
            "en_words": dist([r["en_words"] for r in rows]),
            "en_chars": dist([len(r["en_text"]) for r in rows]),
        },
    }
    write_stats(root, LOAD, stats)
    return stats


def representativeness(pool: dict, test: dict, tol: float = POOL_TOLERANCE_REL) -> dict:
    """SPEC 4.1 check (MUST): the pool's mean prompt tokens within +-``tol`` of the test manifest's; P50/P95 are
    reported alongside. ``pool``/``test``: token-length distributions (``dist``)."""
    rel = pool["mean"] / test["mean"] - 1
    return {"metric": "mean prompt tokens (rendered chat prompt, LLM-S tokenizer)", "tolerance_rel": tol,
            "pool": {k: pool[k] for k in ("mean", "p50", "p95")}, "test": {k: test[k] for k in ("mean", "p50", "p95")},
            "mean_rel_diff": rel, "pass": abs(rel) <= tol}
