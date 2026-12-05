"""Translation and ASR quality (SPEC §5.2): chrF++ (primary), BLEU, WER.

- **chrF++** = sacrebleu ``CHRF(word_order=2)``: character n-grams (n <= 6) plus word uni- and bigrams, F-beta with
  beta = 2. It is the primary metric because it works well for a morphologically rich language like Hindi, where
  exact word matches (BLEU) are harsh.
- **BLEU** = sacrebleu ``BLEU()`` with default settings (13a tokeniser, exp smoothing). Corpus level only: a single
  short sentence often has no matching 4-gram, and its sentence BLEU is 0.
- **WER** (speech mode, P6) = jiwer word error rate after the Whisper English normaliser on both sides. The
  normaliser maps British to American spellings with a table (``normalizer.json``) that ships with every Whisper
  checkpoint; we read it from the Whisper repo at a pinned commit.
- Library versions and sacrebleu signatures are written next to every score so a number can be reproduced exactly.

Run-level convention (``score_run``): every request in the run is scored (warm-up included: quality does not depend
on timing). A failed request counts as an empty translation in the headline score (``all``), so failures lower
quality; ``ok_only`` scores the successful requests alone. Outputs and references are whitespace-stripped.
"""

from __future__ import annotations

import importlib.metadata as md
import json
from functools import lru_cache

WHISPER_NORMALIZER_REPO = "openai/whisper-large-v3-turbo"
WHISPER_NORMALIZER_REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"


def chrf_pp(hyps: list[str], refs: list[str]) -> float:
    from sacrebleu.metrics import CHRF

    return CHRF(word_order=2).corpus_score(hyps, [refs]).score


def bleu(hyps: list[str], refs: list[str]) -> float:
    from sacrebleu.metrics import BLEU

    return BLEU().corpus_score(hyps, [refs]).score


def signatures() -> dict[str, str]:
    from sacrebleu.metrics import BLEU, CHRF

    b, c = BLEU(), CHRF(word_order=2)
    b.corpus_score(["a"], [["a"]])  # sacrebleu fills the signature only after one evaluation
    c.corpus_score(["a"], [["a"]])
    return {"bleu": str(b.get_signature()), "chrf_pp": str(c.get_signature())}


@lru_cache(maxsize=1)
def whisper_english_normalizer():
    """The Whisper English normaliser with its spelling table (downloaded once from the pinned Whisper repo)."""
    from huggingface_hub import hf_hub_download
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    path = hf_hub_download(WHISPER_NORMALIZER_REPO, "normalizer.json", revision=WHISPER_NORMALIZER_REVISION)
    with open(path) as f:
        return EnglishTextNormalizer(json.load(f))


def wer(hyps: list[str], refs: list[str], normalizer=None) -> float:
    """Corpus WER (total edits / total reference words), after ``normalizer`` if given."""
    import jiwer

    if normalizer is not None:
        hyps, refs = [normalizer(h) for h in hyps], [normalizer(r) for r in refs]
    return jiwer.wer(refs, hyps)


def versions() -> dict[str, str]:
    return {lib: md.version(lib) for lib in ("sacrebleu", "jiwer")}


def _scores(hyps: list[str], refs: list[str]) -> dict:
    return {"n": len(hyps), "chrf_pp": chrf_pp(hyps, refs) if hyps else None,
            "bleu": bleu(hyps, refs) if hyps else None}


def score_run(records: list[dict], manifest: dict[str, dict], *, mode: str = "text") -> dict:
    """quality.json content for one run. ``manifest`` maps sample_id -> manifest row (needs ``hi_ref``).

    v1.6 (SPEC 4.1): on a load-pool trace, only requests whose sample has a Hindi reference (the joined ``test``
    samples) are scored; load-only rows (``hi_ref`` null) are counted in ``n_load_only`` and otherwise ignored."""
    all_recs = sorted(records, key=lambda r: r["i"])
    recs = [r for r in all_recs if manifest[r["sample_id"]].get("hi_ref") is not None]
    refs = [manifest[r["sample_id"]]["hi_ref"].strip() for r in recs]
    hyps = [(r.get("output_text") or "").strip() if r["status"] == "ok" else "" for r in recs]
    ok = [k for k, r in enumerate(recs) if r["status"] == "ok"]
    out = {
        "mode": mode,
        "n_scored": len(recs),
        "n_load_only": len(all_recs) - len(recs),
        "n_ok": len(ok),
        "convention": "all = every request, failures scored as empty output; ok_only = successful requests only",
        "all": {"chrf_pp": chrf_pp(hyps, refs) if recs else None, "bleu": bleu(hyps, refs) if recs else None},
        "ok_only": {
            "chrf_pp": chrf_pp([hyps[k] for k in ok], [refs[k] for k in ok]) if ok else None,
            "bleu": bleu([hyps[k] for k in ok], [refs[k] for k in ok]) if ok else None,
        },
        # measured requests only (warm-up excluded), failures scored as empty output: the quality reference of a
        # service-time run is exactly the 265 test samples (SPEC 7.5; its warm-up comes from the dev split)
        "measured": _scores([hyps[k] for k, r in enumerate(recs) if not r.get("warmup")],
                            [refs[k] for k, r in enumerate(recs) if not r.get("warmup")]),
        "wer": None,  # speech mode (P6): ASR transcript vs en_text
        "signatures": signatures(),
        "versions": versions(),
    }
    if mode == "speech":
        asr = [(r.get("asr_text") or "") for r in recs]
        norm = whisper_english_normalizer()
        en = [manifest[r["sample_id"]]["en_text"] for r in recs]
        out["wer"] = wer(asr, en, norm)
        meas = [k for k, r in enumerate(recs) if not r.get("warmup")]  # back_to_back: the 265 test rows
        out["wer_measured"] = wer([asr[k] for k in meas], [en[k] for k in meas], norm) if meas else None
        out["wer_normalizer"] = f"{WHISPER_NORMALIZER_REPO}@{WHISPER_NORMALIZER_REVISION}/normalizer.json"
    return out
