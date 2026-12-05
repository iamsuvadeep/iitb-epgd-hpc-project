"""The single prompt builder used by every backend and the load generator (SPEC §4.3).

Layout (chat messages, rendered by the model's own chat template):

    system:    fixed system prompt                         ┐
    user:      few-shot English #1                         │ shared prefix: identical bytes for every request,
    assistant: few-shot Hindi #1                           │ which is what prefix caching (H4) can reuse
    user:      few-shot English #2                         │
    assistant: few-shot Hindi #2                           ┘
    user:      <source sentence>                           ← the only part that varies

The client sends ``build_messages(...)`` as the OpenAI ``messages`` field; each backend renders it with the
tokenizer's chat template (our HF backends via ``render``; vLLM server-side). Decoding is fixed: greedy
(temperature 0), ``max_tokens = 256``, stop at EOS.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from llmserve.config import ModelConfig, PromptConfig, load_prompt

DEFAULT_PROMPT_CONFIG = Path("configs/prompt.yaml")
SENTINEL = "SOURCE"  # private-use code points: cannot occur in FLEURS text


def build_messages(en_text: str, prompt: PromptConfig) -> list[dict[str, str]]:
    """OpenAI-style messages for one request.

    All contents are whitespace-stripped here, once: some chat templates trim message content (Llama 3.x uses
    ``| trim``) and others do not (ChatML/Qwen), so stripping in one place makes every backend see the same text.
    """
    msgs = [{"role": "system", "content": prompt.system_prompt.strip()}]
    for pair in prompt.few_shot:
        msgs.append({"role": "user", "content": pair.en.strip()})
        msgs.append({"role": "assistant", "content": pair.hi.strip()})
    msgs.append({"role": "user", "content": en_text.strip()})
    return msgs


def request_body(en_text: str, prompt: PromptConfig, model_name: str) -> dict[str, Any]:
    """The JSON body of POST /v1/chat/completions (ARCH §3.3), identical for every backend."""
    return {
        "model": model_name,
        "messages": build_messages(en_text, prompt),
        "max_tokens": prompt.max_new_tokens,
        "temperature": prompt.temperature,
        "stream": True,
    }


def render(tokenizer, messages: list[dict[str, str]], chat_template_kwargs: dict[str, str] | None = None) -> str:
    """Render messages to the exact prompt string the model sees (generation prompt appended)."""
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         **(chat_template_kwargs or {}))


def split_prompt(tokenizer, prompt: PromptConfig, chat_template_kwargs: dict[str, str] | None = None
                 ) -> tuple[str, str]:
    """(shared prefix, suffix) such that render(source) == prefix + source + suffix for any source."""
    text = render(tokenizer, build_messages(SENTINEL, prompt), chat_template_kwargs)
    if text.count(SENTINEL) != 1:
        raise ValueError("chat template did not place the source exactly once")
    prefix, suffix = text.split(SENTINEL)
    return prefix, suffix


# --- tokenizers (offline token counting) ---------------------------------------------------------------------

TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
                   "vocab.json", "merges.txt"]


def load_tokenizer(model: ModelConfig) -> tuple[Any, dict]:
    """Load the model's tokenizer; fall back to its ungated mirror if the official repo is gated.

    Returns (tokenizer, info) where info names the repo actually used, its commit and the tokenizer.json sha256,
    so a mirror can later be checked byte-for-byte against the official tokenizer.
    """
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    candidates = [model.tokenizer or model.id] + ([model.tokenizer_mirror] if model.tokenizer_mirror else [])
    errors = []
    for repo in candidates:
        try:
            rev = None
            if repo == model.id:
                rev = model.revision
            elif repo == model.tokenizer:
                rev = model.tokenizer_revision
            path = Path(snapshot_download(repo, revision=rev,
                                          allow_patterns=TOKENIZER_FILES))
        except Exception as e:  # gated repo, no token, offline...
            errors.append(f"{repo}: {type(e).__name__}")
            continue
        tok = AutoTokenizer.from_pretrained(str(path))
        tj = path / "tokenizer.json"
        info = {
            "repo": repo,
            "commit": path.name,
            "is_mirror": repo != (model.tokenizer or model.id),
            "tokenizer_json_sha256": hashlib.sha256(tj.read_bytes()).hexdigest() if tj.exists() else None,
            "chat_template_kwargs": dict(model.chat_template_kwargs),
            "attempts_failed": errors,
        }
        return tok, info
    raise RuntimeError(f"could not load a tokenizer for {model.id}: {errors}")


class WhitespaceTokenizer:
    """Stand-in tokenizer for fake-backend runs: one token per whitespace-separated word."""

    name = "builtin:whitespace"

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict:
        return {"input_ids": list(range(len(text.split())))}


def output_token_counter(model: ModelConfig):
    """``(count(text) -> int, info)``: counts output tokens by re-tokenising the returned text with the model's
    tokenizer (SPEC 5.1: n_out is backend-independent)."""
    if model.tokenizer == WhitespaceTokenizer.name:
        tok, info = WhitespaceTokenizer(), {"repo": WhitespaceTokenizer.name, "commit": None, "is_mirror": False}
    else:
        tok, info = load_tokenizer(model)

    def count(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    return count, info


def common_prefix_len(seqs: list[list[int]]) -> int:
    if not seqs:
        return 0
    n = min(len(s) for s in seqs)
    for k in range(n):
        first = seqs[0][k]
        if any(s[k] != first for s in seqs[1:]):
            return k
    return n


def token_stats(tokenizer, prompt: PromptConfig, rows: list[dict], chat_template_kwargs: dict[str, str]) -> dict:
    """Token-length statistics of the workload under one tokenizer.

    shared_prefix_tokens is the longest common *token-id* prefix of all rendered prompts: the part a prefix cache
    can actually reuse (the byte prefix can tokenise differently at its boundary, so we count ids, not text).
    """
    from llmserve.workload.fleurs import dist

    prefix, suffix = split_prompt(tokenizer, prompt, chat_template_kwargs)
    ids = []
    for r in rows:
        text = render(tokenizer, build_messages(r["en_text"], prompt), chat_template_kwargs)
        if text != prefix + r["en_text"].strip() + suffix:  # byte-identical shared prefix, checked on real data
            raise AssertionError(f"{r['sample_id']}: rendered prompt is not prefix + source + suffix")
        ids.append(tokenizer(text, add_special_tokens=False)["input_ids"])
    shared = common_prefix_len(ids)
    prompt_lens = [len(x) for x in ids]

    def count(s: str) -> int:
        return len(tokenizer(s, add_special_tokens=False)["input_ids"])

    hi_lens = [count(r["hi_ref"]) for r in rows]
    return {
        "shared_prefix_tokens": shared,
        "shared_prefix_text_tokens": count(prefix),
        "shared_prefix_chars": len(prefix),
        "shared_prefix_sha256": hashlib.sha256(prefix.encode("utf-8")).hexdigest(),
        "suffix_tokens": count(suffix),
        "prompt_tokens": dist(prompt_lens),
        "shared_prefix_fraction_of_prompt": dist([shared / n for n in prompt_lens]),
        "source_tokens": dist([count(r["en_text"]) for r in rows]),
        "hi_ref_tokens": dist(hi_lens),
        "hi_ref_tokens_note": "reference Hindi length under this tokenizer: a proxy for natural output length",
        "hi_ref_over_max_new_tokens": sum(1 for n in hi_lens if n > prompt.max_new_tokens),
    }


def prompt_token_dist(tokenizer, prompt: PromptConfig, rows: list[dict], chat_template_kwargs: dict[str, str]) -> dict:
    """Distribution of rendered-prompt token counts (chat template + shared prefix + source), as in ``token_stats``
    but without the Hindi-reference fields (load-pool rows have none). SPEC 4.1 v1.6 representativeness check."""
    from llmserve.workload.fleurs import dist

    return dist([len(tokenizer(render(tokenizer, build_messages(r["en_text"], prompt), chat_template_kwargs),
                               add_special_tokens=False)["input_ids"]) for r in rows])


def prompt_fingerprint(prompt: PromptConfig) -> str:
    """sha256 of the prompt config contents (system prompt, few-shot pairs, decoding)."""
    return hashlib.sha256(json.dumps(prompt.model_dump(mode="json"), sort_keys=True,
                                     ensure_ascii=False).encode()).hexdigest()


def default_prompt(root: str | os.PathLike = ".") -> PromptConfig:
    return load_prompt(Path(root) / DEFAULT_PROMPT_CONFIG)
