"""Which experiments the cross-phase figures draw (F4, F5, F8). Experiment ids only: every number is read from
``results/`` by ``figures.f4_table`` / ``figures.f5_resolve`` / ``figures.f8_table``. A figure whose experiments are
missing is skipped.

F5 order is SPEC 9.3: baseline → O1 → O2 → +prefix caching → +INT4, plus the chunked-prefill ablation (labelled as an
ablation, compared with the step it modifies, not with INT4).
- ``F5_STEPS`` (P6-AC0(c), spec v1.6): the O2/O3 bars are the p6a re-check under the 60 s window rule, one card
  (``GPU-f7cdccaf``); the baseline and O1 come from P3/P4 (other cards). Every row names its card and busy clock
  (SPEC 7.2 v1.7). The one-card waterfall of SPEC 9.3 v1.7 is P7-AC0; until then this F5 crosses cards, as its
  footer says.
- ``F5_STEPS_P5``: the P5 session-2 values, drawn alongside as a secondary figure labelled with the v1.5 protocol.
- ``F5_STEPS_P7`` (P7-AC0, spec v1.7): **the** F5. Every bar is from card ``GPU-3de20c73`` in session p7a, except the
  O1 strict value, which stays "censored" from P4 (mechanism-bound, cited, another card) as P7-AC0(b) says. The
  baseline's derived tokens/s uses the p7a service-time runs' mean output length. The caption carries the card's
  SPEC 8.4 sustained clock (``F5_P7_ROOFS``). ``F5_STEPS`` (p6a) becomes a labelled secondary figure.
- ``F7``: P7 multi-GPU comparison (SPEC 9.3): capacity per GPU placement, scaling efficiency against the one-GPU
  configuration a replica set copies, and the TP=2 comm share from the p7e traces (rank 0 only, P7-AC3).
"""

from __future__ import annotations

P3_REF_RUN = "p3-baseline-svc/20261109T184653-9bc91b5"  # SPEC 5.4 reference (n_out mean for derived tokens/s)

F4_EXPERIMENTS = ["p5b-fp16pc-svc", "p5b-int4pc-svc"]  # one card, same settings except the weights

BASELINE_STEP = {"name": "baseline (hf_sequential)",
                 "strict": {"kind": "replay", "exp": "p3-baseline-replay", "tier": "strict"},
                 "relaxed": {"kind": "replay_range", "exp": "p4-baseline-replay", "tier": "relaxed"},
                 "tok": {"kind": "replay_tok", "exp": "p4-baseline-replay", "tier": "relaxed", "ref_run": P3_REF_RUN}}
O1_STEP = {"name": "O1 own dynamic batching",
           "strict": {"kind": "censored", "exp": "p4-o1-dyn16-censored"},
           "relaxed": {"kind": "sweep", "exp": "p4-o1-dyn16-sweep"},
           "tok": {"kind": "sweep_tok", "exp": "p4-o1-dyn16-sweep"}}


def _recheck(name: str, exp: str, vs: str | None = None) -> dict:
    """A p6a re-check: one set of runs judged at both tiers (``sweep.json`` strict, ``sweep-relaxed.json``)."""
    step = {"name": name,
            "strict": {"kind": "sweep", "exp": exp},
            "relaxed": {"kind": "sweep", "exp": exp, "file": "sweep-relaxed.json"},
            "tok": {"kind": "sweep_tok", "exp": exp, "file": "sweep-relaxed.json"}}
    return {**step, "vs": vs} if vs else step


def _p5(name: str, stem: str, vs: str | None = None) -> dict:
    step = {"name": name,
            "strict": {"kind": "sweep", "exp": f"{stem}-strict"},
            "relaxed": {"kind": "sweep", "exp": f"{stem}-relaxed"},
            "tok": {"kind": "sweep_tok", "exp": f"{stem}-relaxed"}}
    return {**step, "vs": vs} if vs else step


ABLATION = "ablation: + chunked prefill\n(on + prefix caching, FP16)"

F5_STEPS = [
    BASELINE_STEP,
    O1_STEP,
    _recheck("O2 vLLM FP16", "p6a-fp16-recheck"),
    _recheck("+ prefix caching", "p6a-fp16pc-recheck"),
    _recheck("+ INT4-AWQ", "p6a-int4pc-recheck"),
    _recheck(ABLATION, "p6a-fp16pc-chk-recheck", vs="+ prefix caching"),
]

F5_STEPS_P5 = [
    BASELINE_STEP,
    O1_STEP,
    _p5("O2 vLLM FP16", "p5b-fp16-sweep"),
    _p5("+ prefix caching", "p5b-fp16pc-sweep"),
    _p5("+ INT4-AWQ", "p5b-int4pc-sweep"),
    _p5(ABLATION, "p5b-fp16pc-chk-sweep", vs="+ prefix caching"),
]

# F8 (P6-AC3 v1.7): load levels named by the rate actually measured (median achieved_rps of the level's runs)
# relative to the measured speech capacity (0.1875 req/s, ASR batch 1, p6b-speech-sweep-none, card GPU-ad3468ad).
# "Overload" is the batch planned as "low load" (p6b-speech-lowload, offered 0.5 req/s, achieved 0.418 req/s over its
# 50 measured requests), renamed because the capacity turned out lower (P6 discussion item 5, verifier P6 note 2).
F8_LEVELS = [
    {"label": "zero load (back to back)", "exp": "p6b-speech-svc", "run_ids": None},
    {"label": "below capacity (achieved 0.66 × capacity)", "exp": "p6b-speech-sweep-none",
     "run_ids": ["20261112T081830-97e1f31"]},
    {"label": "at capacity", "exp": "p6b-speech-sweep-none",
     "run_ids": ["20261112T085005-97e1f31", "20261112T093003-97e1f31", "20261112T095127-97e1f31"]},
    {"label": "overload (achieved 2.2 × capacity)", "exp": "p6b-speech-lowload", "run_ids": None},
    {"label": "ASR dynamic(8): 0.25 req/s (its capacity < 0.25, unresolved)", "exp": "p6b-speech-sweep-dyn8",
     "run_ids": ["20261112T110706-97e1f31", "20261112T120252-97e1f31", "20261112T121920-97e1f31"]},
]

# --- P7 (one card, session p7a) ---------------------------------------------------------------------------------

P7A_REF_RUN = "p7a-baseline-svc/20261112T222912-8b850d0"  # the p7a service-time runs (n_out mean 69.0, = P3)
F5_P7_CARD = "GPU-3de20c73-1fea-1875-1447-9f52c15ea6c3"
F5_P7_ROOFS = "p7a-roofs"  # SPEC 8.4 sustained card test at the start and end of session p7a

F5_STEPS_P7 = [
    {"name": "baseline (hf_sequential)",
     "strict": {"kind": "replay", "exp": "p7a-baseline-replay", "tier": "strict"},
     "relaxed": {"kind": "replay_range", "exp": "p7a-baseline-replay", "tier": "relaxed"},
     "tok": {"kind": "replay_tok", "exp": "p7a-baseline-replay", "tier": "relaxed", "ref_run": P7A_REF_RUN}},
    {"name": "O1 own dynamic batching",
     "strict": {"kind": "censored", "exp": "p4-o1-dyn16-censored"},  # P7-AC0(b): cited from P4
     "relaxed": {"kind": "sweep", "exp": "p7a-o1-dyn16-recheck"},
     "tok": {"kind": "sweep_tok", "exp": "p7a-o1-dyn16-recheck"}},
    _recheck("O2 vLLM FP16", "p7a-fp16-recheck"),
    _recheck("+ prefix caching", "p7a-fp16pc-recheck"),
    _recheck("+ INT4-AWQ", "p7a-int4pc-recheck"),
    _recheck(ABLATION, "p7a-fp16pc-chk-recheck", vs="+ prefix caching"),
]

F7 = {
    "capacity": [
        {"group": "LLM-L 8B", "name": "INT4-AWQ, 1 GPU", "exp": "p7b-l-int4-1rep-sweep", "gpus": 1},
        {"group": "LLM-L 8B", "name": "INT4-AWQ, 2 replicas", "exp": "p7b-l-int4-2rep-sweep", "gpus": 2,
         "scales": "INT4-AWQ, 1 GPU"},
        {"group": "LLM-L 8B", "name": "FP16, TP=2", "exp": "p7b-l-fp16tp2-sweep", "gpus": 2},
        {"group": "LLM-S 3B", "name": "best, 1 GPU", "exp": "p7b-s-best-1rep-sweep", "gpus": 1},
        {"group": "LLM-S 3B", "name": "best, 2 replicas", "exp": "p7b-s-best-2rep-sweep", "gpus": 2,
         "scales": "best, 1 GPU"},
    ],
    "comm": ["p7e-l-fp16tp2-profile-r1"],  # P7-AC3: rank 0's traces only (p7e, notes 10)
    "roofs": "p7b-roofs",  # SPEC 8.4 sustained test of the capacity session's two cards (P7-AC4)
}

# F6 (SPEC 8.2, 9.3; P8-AC1): HTA temporal breakdown (compute / non-compute / idle share of the trace's GPU time span)
# of the profiled runs under load, baseline → best. Read from the committed ``hta/temporal_breakdown.csv`` of each run
# (the profiler traces themselves are gitignored). Offered rates differ by row (each was profiled near its own
# operating point); the figure labels them.
F6 = [
    {"name": "baseline (hf_sequential)", "exp": "p3-baseline-profile"},
    {"name": "O1 dynamic(16)", "exp": "p4-o1-dyn16-profile"},
    {"name": "O2 vLLM FP16 + prefix caching", "exp": "p5b-fp16pc-profile"},
    {"name": "+ INT4-AWQ (prefix caching)", "exp": "p5b-int4pc-profile"},
    {"name": "best: FP16 + prefix + chunked prefill", "exp": "p5c-fp16pc-chk-profile"},
]

# Fq (SPEC 9.3; P8-AC1): quality per configuration, from service-time runs over the full ``test`` manifest
# (265 measured requests, 3 runs each), so every row scores the same samples. chrF++/BLEU from ``quality.json →
# measured``; WER (speech) from ``wer_measured``. The SPEC 5.4 output-length guard is computed against ``FQ_REF``.
# O1 has no full-manifest run: its quality is a per-sample comparison with P3's outputs (P4 note §6), cited in the
# report, not drawn here. Chunked prefill is measured in the "best" rows (p6b, gmu 0.70).
FQ_REF = "p3-baseline-svc"
FQ = [
    {"name": "baseline HF FP16 (P3 reference)", "exp": "p3-baseline-svc", "model": "LLM-S 3B"},
    {"name": "vLLM FP16", "exp": "p5-fp16-svc", "model": "LLM-S 3B"},
    {"name": "vLLM FP16 + prefix caching", "exp": "p5b-fp16pc-svc", "model": "LLM-S 3B"},
    {"name": "vLLM INT4-AWQ + prefix caching", "exp": "p5b-int4pc-svc", "model": "LLM-S 3B"},
    {"name": "best (+ chunked prefill), text", "exp": "p6b-text-svc", "model": "LLM-S 3B"},
    {"name": "best, speech (Whisper → LLM)", "exp": "p6b-speech-svc", "model": "LLM-S 3B"},
    {"name": "LLM-L FP16, TP=2", "exp": "p7b-l-fp16tp2-svc", "model": "LLM-L 8B"},
    {"name": "LLM-L INT4-AWQ, 1 GPU", "exp": "p7b-l-int4-1rep-svc", "model": "LLM-L 8B"},
]

# Per-phase roofline figures (R3–R7; ``roofline_phases``). Every point is arithmetic from measured inputs: FLOPs and
# bytes from the model size and measured lengths, time from a measured latency or throughput, roofs from the same
# card. P1/P2 ran on the M1 only (dev model) and P8 has no runs, so they get no roofline.
# Model shape constants (from each model's config): KV bytes per token = layers × 2 (K, V) × KV heads × head dim × 2 B.
ROOFLINE_MODELS = {
    "llm_s": {"params_from": P3_REF_RUN, "kv_bytes_per_token": 28 * 2 * 8 * 128 * 2},
    "llm_l": {"fp16_weights_from": "p7b-l-fp16tp2-svc", "tp_of_weights_from": 2,
              "kv_bytes_per_token": 32 * 2 * 8 * 128 * 2},
}
# Whisper large-v3-turbo encoder (model config): d_model 1280, 32 layers, 1500 positions after the stride-2 conv of
# the fixed 3000-frame (30 s) window. Weights ≈ 12·d²·layers parameters.
WHISPER_ENCODER = {"d_model": 1280, "layers": 32, "positions": 1500}
ROOFLINE_PHASES = [
    {"phase": "P3", "title": "R3 roofline, P3 baseline: Hugging Face, one request at a time (LLM-S FP16)",
     "points": [{"kind": "b1", "label": "decode, batch 1", "exp": "p3-baseline-svc"},
                {"kind": "prefill", "label": "prefill (zero-load TTFT)", "exp": "p3-baseline-svc"}]},
    {"phase": "P4", "title": "R4 roofline, P4: my own request batching (LLM-S FP16, eager Hugging Face)",
     "points": [{"kind": "batchbench", "label": "decode step, batch B", "run": "p4-batchbench/20261110T065224-7af9183"},
                {"kind": "capacity", "label": "O1 dynamic(16) at relaxed capacity", "exp": "p4-o1-dyn16-sweep"}]},
    {"phase": "P5", "title": "R5 roofline, P5: vLLM, prefix caching, chunked prefill, INT4 (LLM-S, one card)",
     "points": [{"kind": "b1", "label": "HF decode, batch 1", "exp": "p5b-hf-svc"},
                {"kind": "b1", "label": "vLLM FP16 decode, batch 1", "exp": "p5b-fp16pc-svc"},
                {"kind": "b1", "label": "vLLM INT4 decode, batch 1", "exp": "p5b-int4pc-svc"},
                {"kind": "capacity", "label": "vLLM FP16 at capacity", "exp": "p5b-fp16-sweep-strict"},
                {"kind": "capacity", "label": "+ prefix caching at capacity", "exp": "p5b-fp16pc-sweep-strict"},
                {"kind": "capacity", "label": "+ INT4 at capacity", "exp": "p5b-int4pc-sweep-strict"},
                {"kind": "capacity", "label": "+ chunked prefill at capacity", "exp": "p5b-fp16pc-chk-sweep-strict"}]},
    {"phase": "P6", "title": "R6 roofline, P6: Whisper encoder vs the LLM on the same card",
     "points": [{"kind": "encoder", "label": "Whisper encoder, batch B", "run": "p6b-asrbench/20261112T055625-97e1f31",
                 "batches": [1, 8]},
                {"kind": "capacity", "label": "LLM best config at text capacity", "exp": "p6b-text-coloc-recheck"}]},
    {"phase": "P7a", "title": "R7a roofline, P7 one-card waterfall (session p7a, LLM-S)",
     "points": [{"kind": "b1", "label": "baseline decode, batch 1", "exp": "p7a-baseline-svc"},
                {"kind": "capacity", "label": "O1 dynamic(16) at relaxed capacity", "exp": "p7a-o1-dyn16-recheck"},
                {"kind": "capacity", "label": "O2 vLLM FP16 at capacity", "exp": "p7a-fp16-recheck"},
                {"kind": "capacity", "label": "+ prefix caching at capacity", "exp": "p7a-fp16pc-recheck"},
                {"kind": "capacity", "label": "+ INT4 at capacity", "exp": "p7a-int4pc-recheck"},
                {"kind": "capacity", "label": "+ chunked prefill at capacity", "exp": "p7a-fp16pc-chk-recheck"}]},
    {"phase": "P7b", "title": "R7b roofline, P7 two GPUs: LLM-L 8B, per GPU (session p7b)",
     "points": [{"kind": "b1", "label": "TP=2 FP16 decode, batch 1 (per GPU)", "exp": "p7b-l-fp16tp2-svc",
                 "model": "llm_l", "tp": 2},
                {"kind": "capacity", "label": "TP=2 FP16 at capacity (per GPU)", "exp": "p7b-l-fp16tp2-sweep",
                 "model": "llm_l", "tp": 2, "weights_from": "p7b-l-fp16tp2-svc"},
                {"kind": "b1", "label": "INT4 replica decode, batch 1", "exp": "p7b-l-int4-1rep-svc",
                 "model": "llm_l"},
                {"kind": "capacity", "label": "INT4 replica at capacity", "exp": "p7b-l-int4-1rep-sweep",
                 "model": "llm_l", "weights_from": "p7b-l-int4-1rep-svc"}]},
]
