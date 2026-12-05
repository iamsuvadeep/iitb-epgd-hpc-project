"""hf_sequential helpers that need no model (P2-AC2): streamer and the macOS 13 MPS workarounds."""

import pytest
import torch

from llmserve.backends import hf_sequential as hs


def test_isin_eq_matches_torch_isin():
    x = torch.tensor([[1, 5, 7, 151645], [0, 151643, 3, 3]])
    for t in (torch.tensor([151645, 151643]), torch.tensor(3), 7, [1, 2]):
        assert torch.equal(hs.isin_eq(x, t), torch.isin(x, torch.as_tensor(t)))


def test_patched_cumsum_exact_on_mps():
    if not torch.backends.mps.is_available() or not hs.old_macos():
        pytest.skip("only relevant on macOS < 14 with MPS")
    assert hs.patch_for_old_macos()
    x = torch.randint(0, 3, (2, 600), dtype=torch.int64)
    ref = x.cumsum(-1)
    got = x.to("mps").cumsum(-1)
    assert got.dtype == torch.int64 and torch.equal(got.cpu(), ref)
    assert torch.equal(torch.cumsum(x.to("mps"), 0).cpu(), torch.cumsum(x, 0))
    assert torch.equal(torch.ones(4).cumsum(0), torch.tensor([1.0, 2, 3, 4]))  # other dtypes untouched


class Tok:
    """Byte-level toy tokenizer: each id is one UTF-8 byte, so a Devanagari character spans 3 tokens."""

    def decode(self, ids, skip_special_tokens=True):
        return bytes(ids).decode("utf-8", errors="replace")


def test_delta_streamer_emits_per_token_and_holds_incomplete_characters():
    out = []
    s = hs.DeltaStreamer(Tok(), out.append)
    s.put(torch.tensor([[1, 2, 3]]))  # the prompt: ignored
    text = "a नम"
    for b in text.encode():
        s.put(torch.tensor([b]))
    s.end()
    assert "".join(out) == text
    assert "�" not in "".join(out)
    assert out[0] == "a"  # first token streamed immediately, not held until a space
    assert len(out) == 4  # "a", " ", "न", "म": one chunk per completed character
