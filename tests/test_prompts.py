"""Shared prompt builder (P1-AC3, SPEC §4.3)."""

import os
from datetime import datetime
from pathlib import Path

import jinja2
import pytest

from llmserve import config, prompts

ROOT = Path(__file__).resolve().parents[1]
PROMPT = config.load_prompt(ROOT / "configs" / "prompt.yaml")

SOURCES = [
    "Hello world.",
    'He said "no" (twice) — then left.',
    "Numbers: 21 to 20, 3.5 km, $10.",
    "A much longer sentence " * 10,
    "Ünïcödé and emoji 🙂.",
    "",
    "Ends with a newline\n",
]

CHATML = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


class FakeTokenizer:
    """Offline stand-in: ChatML template, one token per character."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kw):
        assert tokenize is False
        return jinja2.Template(CHATML).render(messages=messages, add_generation_prompt=add_generation_prompt, **kw)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_message_structure():
    m = prompts.build_messages("Source.", PROMPT)
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert m[0]["content"] == ("You are a professional English→Hindi translator. "
                               "Output only the Hindi translation.")
    assert m[1]["content"] == PROMPT.few_shot[0].en and m[2]["content"] == PROMPT.few_shot[0].hi
    assert m[-1] == {"role": "user", "content": "Source."}
    assert prompts.build_messages("  padded \n", PROMPT)[-1]["content"] == "padded"  # stripped once, here


def test_few_shot_ids_fixed_in_config():
    assert [p.fleurs_id for p in PROMPT.few_shot] == [1511, 1531]
    assert all(p.sample_id.startswith("dev-") for p in PROMPT.few_shot)


def test_request_body_decoding_is_greedy_256():
    b = prompts.request_body("x", PROMPT, "m")
    assert b["temperature"] == 0.0 and b["max_tokens"] == 256 and b["stream"] is True
    assert b["messages"] == prompts.build_messages("x", PROMPT)


def test_shared_prefix_byte_identical_across_samples():
    tok = FakeTokenizer()
    prefix, suffix = prompts.split_prompt(tok, PROMPT)
    rendered = [prompts.render(tok, prompts.build_messages(s, PROMPT)) for s in SOURCES]
    for s, text in zip(SOURCES, rendered, strict=True):
        assert text.encode() == (prefix + s.strip() + suffix).encode()
        assert text.encode()[: len(prefix.encode())] == prefix.encode()
    # the prefix contains the system prompt and both few-shot pairs, and nothing sample-specific
    assert PROMPT.system_prompt in prefix and PROMPT.few_shot[1].hi in prefix
    assert os.path.commonprefix(rendered).startswith(prefix)


def test_token_stats_common_prefix():
    tok = FakeTokenizer()
    rows = [{"sample_id": f"t{k}", "en_text": s, "hi_ref": "नमस्ते"} for k, s in enumerate(SOURCES[:3])]
    st = prompts.token_stats(tok, PROMPT, rows, {})
    prefix, _ = prompts.split_prompt(tok, PROMPT)
    # one token per char; sources start with different chars, so the common id-prefix is exactly the prefix
    assert st["shared_prefix_tokens"] == len(prefix) == st["shared_prefix_text_tokens"]
    assert st["hi_ref_tokens"]["p50"] == len("नमस्ते")
    assert st["hi_ref_over_max_new_tokens"] == 0
    long = [{"sample_id": "t", "en_text": "a", "hi_ref": "ह" * 257}]
    assert prompts.token_stats(tok, PROMPT, long, {})["hi_ref_over_max_new_tokens"] == 1


def test_common_prefix_len():
    assert prompts.common_prefix_len([[1, 2, 3], [1, 2, 4], [1, 2]]) == 2
    assert prompts.common_prefix_len([[5], [6]]) == 0
    assert prompts.common_prefix_len([]) == 0


def test_template_must_place_source_once():
    class Dup(FakeTokenizer):
        def apply_chat_template(self, messages, **kw):
            return messages[-1]["content"] * 2

    with pytest.raises(ValueError):
        prompts.split_prompt(Dup(), PROMPT)


# --- real tokenizers, only if already in the local HF cache (no download in the default suite) --------------

def _cached_tokenizer(repo):
    try:
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        path = snapshot_download(repo, allow_patterns=prompts.TOKENIZER_FILES, local_files_only=True)
        return AutoTokenizer.from_pretrained(path)
    except Exception:
        pytest.skip(f"{repo} tokenizer not in local cache")


@pytest.mark.parametrize("repo", ["unsloth/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"])
def test_real_template_prefix_identical(repo):
    tok = _cached_tokenizer(repo)
    kw = {"date_string": "26 Jul 2024"} if "Llama" in repo else {}
    prefix, suffix = prompts.split_prompt(tok, PROMPT, kw)
    for s in SOURCES:
        assert prompts.render(tok, prompts.build_messages(s, PROMPT), kw) == prefix + s.strip() + suffix


def test_llama_date_pin_is_needed():
    """Without date_string the Llama 3.x template embeds *today's* date, so the prefix would drift by day."""
    tok = _cached_tokenizer("unsloth/Llama-3.2-3B-Instruct")
    pinned, _ = prompts.split_prompt(tok, PROMPT, {"date_string": "26 Jul 2024"})
    assert "Today Date: 26 Jul 2024" in pinned
    before = datetime.now().strftime("%d %b %Y")
    unpinned, _ = prompts.split_prompt(tok, PROMPT, {})
    after = datetime.now().strftime("%d %b %Y")
    # filled from strftime_now() = the current date (checked on both sides of the call in case midnight passes)
    assert f"Today Date: {before}" in unpinned or f"Today Date: {after}" in unpinned
    assert unpinned != pinned  # so without the pin the "shared" prefix changes from day to day
    # and the pinned prefix does not depend on the date at all
    assert prompts.split_prompt(tok, PROMPT, {"date_string": "26 Jul 2024"})[0] == pinned
