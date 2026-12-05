"""Generate, save and load open-loop arrival traces (ARCH §3.2, SPEC §7.1).

A trace fixes *when* each request is sent and *which* sample it carries, so every configuration replays exactly
the same workload. Arrivals are a Poisson process: inter-arrival gaps ~ Exponential(mean = 1/rate); request i is
scheduled at t_offset_s = gap_0 + ... + gap_i.

Samples are drawn **without replacement** (spec v1.1, ADR-008): the first n entries of a seeded permutation of the
manifest (ordered by sample_id), so no prompt repeats within a trace and a prefix cache cannot reuse a whole prompt.
n may not exceed the manifest size.

Two seeded streams, both derived from ``seed``: the gaps come from ``default_rng(seed)``; the permutation from
``default_rng([seed, 1])``. Keeping the permutation independent of the rate means traces with the same seed at
different rates (a capacity sweep) carry the same requests in the same order: only the spacing changes (common
random numbers, which lowers the noise of comparisons between sweep points). The trace is a pure function of
(manifest, rate, n, seed).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from llmserve import schema

MODES = ("text", "speech")
TEST_MANIFEST_SIZE = 265  # joined FLEURS en->hi test samples (results/workload/fleurs_en_hi_test.stats.json)


def trace_source(mode: str, n: int, test_size: int = TEST_MANIFEST_SIZE) -> str:
    """Which manifest a trace of ``n`` requests comes from (SPEC 4.1 v1.6 "Scope", ARCH 3.2 "Long traces"): ``test``
    when n <= 265; the text load pool (``load``) when a text trace needs more. Speech traces use test audio only, so a
    speech trace needing n > 265 needs a change request."""
    if n <= test_size:
        return "test"
    if mode == "speech":
        raise ValueError(f"a speech trace of n={n} > {test_size} needs a CR (SPEC 4.1: speech uses test audio only)")
    return "load"


def text_trace_source(n: int) -> str:
    return trace_source("text", n)


def window_trace_length(rate_rps: float, window_s: float = 60.0, min_measured: int = 200) -> int:
    """Smallest trace length n whose measured part (n minus the SPEC 7.1 warm-up) has
    >= max(min_measured, ceil(window_s * rate)) requests: the v1.6 steady-state window (SPEC 7.1, ADR-013). The
    measured send times then span ~window_s on average (a Poisson trace; the realised span is reported per run)."""
    from llmserve.analysis.metrics import warmup_count

    need = max(min_measured, math.ceil(window_s * rate_rps - 1e-9))
    n = need
    while n - warmup_count(n) < need:
        n += 1
    return n


def trace_id(mode: str, rate_rps: float, n: int, seed: int, manifest_sha256: str) -> str:
    """Deterministic, human-readable ID, e.g. ``text-r0.5-n300-s1-3f2a9c1d``."""
    return f"{mode}-r{rate_rps:g}-n{n}-s{seed}-{manifest_sha256[:8]}"


def make_trace(manifest: list[dict], manifest_sha256: str, mode: str, rate_rps: float, n: int,
               seed: int) -> tuple[dict, list[dict]]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if rate_rps <= 0 or n <= 0:
        raise ValueError("rate_rps and n must be positive")
    if not manifest:
        raise ValueError("empty manifest")
    ids = sorted(m["sample_id"] for m in manifest)
    if len(set(ids)) != len(ids):
        raise ValueError("manifest has duplicate sample_id")
    if n > len(ids):
        raise ValueError(f"n={n} > manifest size {len(ids)}: traces sample without replacement (ARCH 3.2)")
    gaps = np.random.default_rng(seed).exponential(scale=1.0 / rate_rps, size=n)
    picks = np.random.default_rng([seed, 1]).permutation(len(ids))[:n]
    offsets = np.cumsum(gaps)
    rows = [{"i": i, "t_offset_s": float(offsets[i]), "sample_id": ids[int(picks[i])]} for i in range(n)]
    header = {
        "trace_id": trace_id(mode, rate_rps, n, seed, manifest_sha256),
        "mode": mode,
        "rate_rps": float(rate_rps),
        "n_requests": n,
        "seed": seed,
        "manifest_sha256": manifest_sha256,
        "created": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return header, rows


def warmup_sample_ids(dev_manifest: list[dict], exclude_fleurs_ids: set[int], n: int, seed: int) -> list[str]:
    """Warm-up samples for service-time runs (SPEC §7.5 step 1): the first ``n`` of a seeded permutation of the
    ``dev`` manifest (ordered by sample_id), few-shot examples excluded (they are already in every prompt)."""
    ids = sorted(m["sample_id"] for m in dev_manifest if m["fleurs_id"] not in exclude_fleurs_ids)
    if n > len(ids):
        raise ValueError(f"warm-up n={n} > {len(ids)} eligible dev samples")
    picks = np.random.default_rng([seed, 2]).permutation(len(ids))[:n]
    return [ids[int(k)] for k in picks]


def _lines(header: dict, rows: list[dict]) -> str:
    return "".join(json.dumps(x) + "\n" for x in [header, *rows])


def write_trace(out_dir: str | Path, header: dict, rows: list[dict]) -> Path:
    """Save ``<out_dir>/<trace_id>.jsonl``.

    Saved traces are never rewritten: if the file exists with the same content (ignoring ``created``) it is left
    untouched; if it exists with different content, FileExistsError.
    """
    p = Path(out_dir) / f"{header['trace_id']}.jsonl"
    if p.exists():
        old_h, old_rows = load_trace(p)
        same = old_rows == rows and {k: v for k, v in old_h.items() if k != "created"} == {
            k: v for k, v in header.items() if k != "created"}
        if not same:
            raise FileExistsError(f"{p} exists with different content; traces are immutable")
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(_lines(header, rows))
    return p


def load_trace(path: str | Path) -> tuple[dict, list[dict]]:
    """Load and validate a trace file."""
    with open(path) as f:
        lines = [json.loads(line) for line in f if line.strip()]
    if not lines:
        raise ValueError(f"{path}: empty trace")
    header, rows = lines[0], lines[1:]
    schema.TraceHeader.model_validate(header)
    for r in rows:
        schema.TraceRow.model_validate(r)
    if header["n_requests"] != len(rows):
        raise ValueError(f"{path}: header n_requests={header['n_requests']} but {len(rows)} rows")
    if [r["i"] for r in rows] != list(range(len(rows))):
        raise ValueError(f"{path}: row indices must be 0..n-1 in order")
    ids = [r["sample_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: repeated sample_id (traces sample without replacement, spec v1.1)")
    t = [r["t_offset_s"] for r in rows]
    if t != sorted(t):
        raise ValueError(f"{path}: t_offset_s must be non-decreasing")
    return header, rows


def max_window_rate(n_max: int, window_s: float = 60.0, min_measured: int = 200, digits: int = 2) -> float:
    """Largest rate (rounded down to ``digits`` decimals) whose steady-state window trace fits in ``n_max``
    requests (P6: speech traces use the 265 test samples only, SPEC 4.1): 3.96 req/s for 265, 60 s, 200."""
    from llmserve.analysis.metrics import warmup_count

    measured = n_max - warmup_count(n_max)
    if measured < min_measured:
        raise ValueError(f"n_max={n_max} cannot hold {min_measured} measured requests")
    r = math.floor(measured / window_s * 10**digits) / 10**digits
    while window_trace_length(r, window_s, min_measured) > n_max:
        r = round(r - 10**-digits, digits)
    return r
