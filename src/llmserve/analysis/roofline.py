"""Roofline predictions for a decoder LLM step (P4 F1, the batching simulator, analysis notes).

These are **predictions** from measured roofs (``llmserve roofs``), never measurements.

A decode step for a batch of B sequences, each attending over ``ctx`` positions (left-padded batches: every row is
padded to the longest prompt, so ``ctx`` is the padded length plus the tokens generated so far):

- **bytes** = W + B · ctx · kv: every weight is read once per step, whatever B is (the batch shares them), and every
  row reads its own K/V cache. W = weight bytes, kv = K+V bytes per token over all layers.
- **FLOPs** = 2 · N · B: one multiply-add per parameter per row (N = parameters). Attention adds 4 · layers · ctx ·
  d_attn per row, under 2 % of 2 · N at the P4 lengths (Llama-3.2-3B, ctx ≈ 300), so it is left out.
- time ≥ max(bytes / BW, FLOPs / F): the step cannot be faster than moving its bytes or doing its FLOPs. The larger
  term names the bound. With W ≫ B · ctx · kv the step time barely grows with B while the work grows ×B: that is
  why batching helps (H2).

A prefill of B prompts padded to L tokens: bytes = W + B · L · kv (weights read, KV written), FLOPs = 2 · N · B · L.

**Roofs.** BW = the large-copy bandwidth (``roofs.bandwidth_gbps``, the primary roof by rule). Two compute roofs:
*burst* = ``roofs.fp16_tflops`` (best matrix size) and the *large-matmul rate* = the median TFLOP/s of the
**largest** matmul of the short roofs test (n = 8192; the T4 hits its 70 W cap and clocks down: P3 analysis, 42.6 burst
vs ~24). The field is called ``tflops_sustained`` for history, but it is **not** the SPEC 8.4 60 s sustained test
(``roofs.json → sustained``, P7 on), which can read differently on the same card. Predictions use the large-matmul
rate unless stated.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Roofs:
    bw_gbps: float
    tflops_sustained: float
    tflops_burst: float
    run_id: str | None = None
    exp_id: str | None = None
    card: str | None = None

    @classmethod
    def from_json(cls, r: dict, card: str | None = None) -> Roofs:
        mm = r["matmul"]
        largest = max(mm, key=lambda k: int(k))
        return cls(bw_gbps=r["roofs"]["bandwidth_gbps"], tflops_sustained=mm[largest]["tflops"]["median"],
                   tflops_burst=r["roofs"]["fp16_tflops"], run_id=r.get("run_id"), exp_id=r.get("exp_id"), card=card)


def decode_step(b: int, ctx: float, *, weight_bytes: float, n_params: float, kv_bytes_per_token: float,
                roofs: Roofs, sustained: bool = True) -> dict:
    """Roofline lower bound of one decode step (seconds) for B rows over ``ctx`` positions."""
    byts = weight_bytes + b * ctx * kv_bytes_per_token
    flops = 2.0 * n_params * b
    tf = roofs.tflops_sustained if sustained else roofs.tflops_burst
    mem_s, comp_s = byts / (roofs.bw_gbps * 1e9), flops / (tf * 1e12)
    return {"bytes": byts, "flops": flops, "intensity": flops / byts, "mem_s": mem_s, "compute_s": comp_s,
            "t_s": max(mem_s, comp_s), "bound": "memory" if mem_s >= comp_s else "compute"}


def prefill(b: int, length: float, *, weight_bytes: float, n_params: float, kv_bytes_per_token: float,
            roofs: Roofs, sustained: bool = True) -> dict:
    """Roofline lower bound of the prefill of B prompts padded to ``length`` tokens (seconds)."""
    byts = weight_bytes + b * length * kv_bytes_per_token
    flops = 2.0 * n_params * b * length
    tf = roofs.tflops_sustained if sustained else roofs.tflops_burst
    mem_s, comp_s = byts / (roofs.bw_gbps * 1e9), flops / (tf * 1e12)
    return {"bytes": byts, "flops": flops, "intensity": flops / byts, "mem_s": mem_s, "compute_s": comp_s,
            "t_s": max(mem_s, comp_s), "bound": "memory" if mem_s >= comp_s else "compute"}


def crossover_batch(ctx: float, *, weight_bytes: float, n_params: float, kv_bytes_per_token: float,
                    roofs: Roofs, sustained: bool = True) -> float | None:
    """Batch size at which the decode step turns compute-bound (mem_s == compute_s), or None if it never does
    (the per-row KV traffic alone outruns the per-row FLOPs)."""
    tf = (roofs.tflops_sustained if sustained else roofs.tflops_burst) * 1e12
    bw = roofs.bw_gbps * 1e9
    # W/bw + B·ctx·kv/bw = 2·N·B/tf  ->  B = (W/bw) / (2N/tf - ctx·kv/bw)
    per_row = 2.0 * n_params / tf - ctx * kv_bytes_per_token / bw
    return None if per_row <= 0 else (weight_bytes / bw) / per_row


def all_roofs(results: Path) -> list[tuple[Path, dict]]:
    """Every ``roofs.json`` under results/ with its run dir, oldest first."""
    return sorted(((p.parent, json.loads(p.read_text())) for p in Path(results).glob("*/*/roofs.json")),
                  key=lambda x: x[0].name)


def roofs_for(results: Path, run_dir: Path) -> tuple[Roofs | None, str]:
    """Roofs to judge a run against (SPEC 7.2 v1.3: cards differ, so roofs come from the same card):
    the roofs run on the **same GPU card** closest in time; else none. Returns (roofs, how it was matched)."""
    from llmserve.analysis.figures import run_card

    card = run_card(results, run_dir)
    if card is None:
        return None, "the run's GPU card is unknown"
    same = [(rd, r) for rd, r in all_roofs(results) if run_card(results, rd) == card]
    if not same:
        return None, f"no roofs run on card {card[:12]}"
    rd, r = min(same, key=lambda x: abs(_ts(x[0].name) - _ts(Path(run_dir).name)))
    return Roofs.from_json(r, card=card), f"same card {card[:12]} (roofs run {rd.parent.name}/{rd.name})"


def _ts(run_id: str) -> float:
    from datetime import datetime

    return datetime.strptime(run_id.split("-")[0], "%Y%m%dT%H%M%S").timestamp()
