"""Quality metrics (P2-AC6): chrF++, BLEU, WER against known values."""

import pytest
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

from llmserve.eval import quality

# The example from the sacrebleu README (two reference streams). The README prints BLEU = 48.53 and chrF2 = 59.73.
SYS = ["The dog bit the man.", "It wasn't surprising.", "The man had just bitten him."]
REFS = [["The dog bit the man.", "It was not unexpected.", "The man bit him first."],
        ["The dog had bit the man.", "No one was surprised.", "The man had bitten the dog."]]


def test_bleu_matches_sacrebleu_readme():
    from sacrebleu.metrics import BLEU

    assert BLEU().corpus_score(SYS, REFS).score == pytest.approx(48.53, abs=0.005)
    # our wrapper is single-reference: with only the first reference stream the value is different but fixed
    assert quality.bleu(SYS, REFS[0]) == pytest.approx(BLEU().corpus_score(SYS, [REFS[0]]).score)


def test_chrf_matches_sacrebleu_readme_and_chrfpp_uses_word_bigrams():
    from sacrebleu.metrics import CHRF

    assert CHRF().corpus_score(SYS, REFS).score == pytest.approx(59.73, abs=0.005)  # README value (chrF2)
    pp = CHRF(word_order=2).corpus_score(SYS, REFS).score
    assert pp == pytest.approx(59.15, abs=0.005)  # regression value under sacrebleu 2.6.0, chrF2++
    assert quality.chrf_pp(SYS, REFS[0]) == pytest.approx(CHRF(word_order=2).corpus_score(SYS, [REFS[0]]).score)
    assert "nw:2" in quality.signatures()["chrf_pp"]  # word n-gram order 2 = chrF++


def test_identity_and_disjoint_hindi():
    refs = ["नमस्ते दुनिया।", "भारत एक देश है।"]
    assert quality.chrf_pp(refs, refs) == pytest.approx(100.0)
    assert quality.bleu(refs, refs) == pytest.approx(100.0)
    assert quality.chrf_pp(["zzz qqq", "xxx"], refs) == pytest.approx(0.0)
    assert quality.bleu(["zzz qqq", "xxx"], refs) == pytest.approx(0.0)


def test_wer_hand_computed():
    # ref "the cat sat on the mat" (6 words) vs hyp "the cat sit on mat": 1 substitution + 1 deletion = 2/6
    assert quality.wer(["the cat sit on mat"], ["the cat sat on the mat"]) == pytest.approx(1 / 3)
    # corpus WER = total edits / total ref words: (0 + 1) / (2 + 2)
    assert quality.wer(["a b", "c x"], ["a b", "c d"]) == pytest.approx(0.25)


def test_wer_with_whisper_normaliser():
    norm = EnglishTextNormalizer({"colour": "color"})  # the real table maps British -> American spellings
    # case, punctuation, "Mr." and spelling differences vanish after normalisation
    assert quality.wer(["mister smith's color!"], ["Mr. Smith's colour"], norm) == pytest.approx(0.0)
    assert quality.wer(["mister smith's color!"], ["Mr. Smith's colour"]) > 0


@pytest.mark.smoke
def test_real_whisper_normaliser_table():
    norm = quality.whisper_english_normalizer()
    assert norm("The colour of the theatre") == norm("the color of the theater")


def test_score_run_counts_failures_as_empty():
    manifest = {"a": {"hi_ref": "नमस्ते दुनिया।"}, "b": {"hi_ref": "भारत एक देश है।"}}
    recs = [{"i": 0, "sample_id": "a", "status": "ok", "output_text": " नमस्ते दुनिया।\n"},
            {"i": 1, "sample_id": "b", "status": "error", "output_text": None}]
    q = quality.score_run(recs, manifest)
    assert q["n_scored"] == 2 and q["n_ok"] == 1
    assert q["ok_only"]["chrf_pp"] == pytest.approx(100.0)
    assert 0 < q["all"]["chrf_pp"] < 100
    assert set(q["versions"]) == {"sacrebleu", "jiwer"} and q["wer"] is None
