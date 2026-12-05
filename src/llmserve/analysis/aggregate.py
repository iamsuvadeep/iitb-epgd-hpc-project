"""Aggregate run directories (``llmserve analyze``), reading only ``results/``.

- ``analyze_run(run_dir)``: recompute the summary from ``requests.jsonl`` and quality from the outputs, and check that
  they agree with the stored ``summary.json`` / ``quality.json`` (a tamper/consistency check: result files are never
  hand-edited, so a recomputation must reproduce them). HTA is added in P3 (GPU traces only).
- ``aggregate_experiment(exp_dir)``: group an experiment's runs by offered rate (one *point* per trace rate) and
  report, per point, the **median and min–max** over repeats (SPEC §7.1) plus the median-based SLO verdict. Written to
  ``results/<exp_id>/aggregate.json``.
"""

from __future__ import annotations

import gzip
import json
import math
import statistics
from pathlib import Path

from llmserve.analysis import capacity, metrics

KEYS = {  # aggregate name -> path in summary.json
    "ttft_p50_s": ("latency", "ttft_s", "p50"), "ttft_p95_s": ("latency", "ttft_s", "p95"),
    "tpot_p50_s": ("latency", "tpot_s", "p50"), "tpot_p95_s": ("latency", "tpot_s", "p95"),
    "e2e_p50_s": ("latency", "e2e_s", "p50"), "e2e_p95_s": ("latency", "e2e_s", "p95"),
    "itl_p50_s": ("latency", "itl_s", "p50"), "itl_p95_s": ("latency", "itl_s", "p95"),
    "achieved_rps": ("achieved_rps",), "output_tokens_per_s": ("output_tokens_per_s",),
    "goodput_rps": ("goodput_rps",), "success_rate": ("success_rate",), "send_lag_p99_ms": ("send_lag_ms", "p99"),
    # v1.2 (SPEC §5.2): absent in pre-v1.2 summaries, so only compared when stored
    "n_out_mean": ("output_len", "mean"), "n_out_p50": ("output_len", "p50"), "n_out_p95": ("output_len", "p95"),
    "cap_hit_rate": ("cap_hit", "rate"),
}
V12_KEYS = {"n_out_mean", "n_out_p50", "n_out_p95", "cap_hit_rate"}


def n_warmup_of(meta: dict) -> int | None:
    """Explicit warm-up count of a service-time (back_to_back) run, from its resolved config; else None."""
    lg = (meta.get("config") or {}).get("loadgen") or {}
    return lg.get("warmup_n") if lg.get("mode") == "back_to_back" else None


def _get(d, path):
    for k in path:
        if d is None:
            return None
        d = d.get(k)
    return d


def load_requests(run_dir: Path) -> list[dict]:
    p = run_dir / "requests.jsonl"
    if p.exists():
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    with gzip.open(run_dir / "requests.jsonl.gz", "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


def run_dirs(exp_dir: Path) -> list[Path]:
    return sorted(p for p in exp_dir.iterdir() if p.is_dir() and (p / "meta.json").exists())


def early_stop_bound_of(meta: dict, summ: dict) -> float | None:
    """The early-stop TTFT bound a run used (recorded in its resolved config since P2 round 1). Older early-stopped
    sweep runs did not record it: their sweep default was 5 x the strict TTFT bound."""
    b = ((meta.get("config") or {}).get("loadgen") or {}).get("early_stop_ttft_s")
    if b is None and summ.get("early_stopped"):
        b = metrics.EARLY_STOP_FACTOR * metrics.SLOS[summ["slo"]["name"]].ttft_p95_max_s
    return b


def resummarize(run_dir: Path, meta: dict, stored: dict) -> dict:
    """The summary re-derived from requests.jsonl (both SLO tiers, v1.4), early stop applied as the run recorded it."""
    re = metrics.summarize(load_requests(run_dir), n_total=stored["n_requests_total"],
                           slo=metrics.SLOS[stored["slo"]["name"]], run_id=stored["run_id"], exp_id=stored["exp_id"],
                           n_warmup=n_warmup_of(meta))
    if stored.get("early_stopped"):
        metrics.apply_early_stop(re, early_stop_bound_of(meta, stored))
    return re


def with_relaxed(run_dir: Path, meta: dict, summ: dict) -> tuple[dict, bool]:
    """``summ`` with its v1.4 ``slo_relaxed`` block; for a pre-v1.4 run it is backfilled from requests.jsonl (ARCH
    3.5). The stored file is never edited. Returns (summary, backfilled)."""
    if "slo_relaxed" in summ:
        return summ, False
    return {**summ, "slo_relaxed": resummarize(run_dir, meta, summ)["slo_relaxed"]}, True


def analyze_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    stored = json.loads((run_dir / "summary.json").read_text())
    re = resummarize(run_dir, meta, stored)
    diffs = []
    for name, path in KEYS.items():
        if name in V12_KEYS and path[0] not in stored:
            continue  # pre-v1.2 run
        a, b = _get(stored, path), _get(re, path)
        if (a is None) != (b is None) or (a is not None and not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)):
            diffs.append(name)
    if stored["slo"]["meets"] != re["slo"]["meets"]:
        diffs.append("slo.meets")
    if "slo_relaxed" in stored and ((stored["slo_relaxed"] or {}).get("meets")
                                    != (re["slo_relaxed"] or {}).get("meets")):
        diffs.append("slo_relaxed.meets")
    return {"run_id": meta["run_id"], "consistent": not diffs, "diffs": diffs, "summary": re}


def _stat(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"median": None, "min": None, "max": None}
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals)}


def aggregate_experiment(exp_dir: Path) -> dict:
    exp_dir = Path(exp_dir)
    groups: dict[float, list[tuple[dict, dict, dict | None]]] = {}
    backfilled = set()
    for rd in run_dirs(exp_dir):
        meta = json.loads((rd / "meta.json").read_text())
        summ, bf = with_relaxed(rd, meta, json.loads((rd / "summary.json").read_text()))
        if bf:
            backfilled.add(meta["run_id"])
        q = json.loads((rd / "quality.json").read_text()) if (rd / "quality.json").exists() else None
        groups.setdefault(meta["offered_rps"], []).append((meta, summ, q))
    points = []
    for rate, items in sorted(groups.items(), key=lambda kv: (kv[0] is not None, kv[0] or 0)):
        summs = [s for _, s, _ in items]
        valid = [s for s in summs if s["send_lag_ms"]["valid"]]
        meta0 = items[0][0]
        bounds = [(m["config"].get("loadgen") or {}).get("early_stop_ttft_s") for m, _, _ in items]
        if any(s.get("early_stopped") for s in summs) and not any(bounds):
            # older sweep runs did not record the effective bound: the sweep default is 5 x the SLO's TTFT bound
            bounds = [5 * metrics.SLOS[summs[0]["slo"]["name"]].ttft_p95_max_s]
        pt = {
            "offered_rps": rate, "users": None if rate is None else 10 * rate,
            "mode": (meta0["config"].get("loadgen") or {}).get("mode", "open_loop"),
            "n_runs": len(items), "n_valid": len(valid),
            "run_ids": [m["run_id"] for m, _, _ in items], "trace_ids": sorted({m["trace_id"] for m, _, _ in items}),
            "platform": meta0["platform"], "model": meta0["models"][0]["id"],
            "backend": meta0["config"]["backend"]["name"],
            "early_stopped": [bool(s.get("early_stopped")) for s in summs],
            "all_valid_early_stopped": bool(valid) and all(s.get("early_stopped") for s in valid),
            "early_stop_ttft_s": next((b for b in bounds if b), None),
            "verdict": capacity.point_verdict(valid, metrics.SLOS[summs[0]["slo"]["name"]]) if valid else None,
            # v1.4: relaxed tier (text only); backfilled from requests.jsonl for pre-v1.4 runs
            "verdict_relaxed": (capacity.point_verdict(valid, metrics.RELAXED_SLOS[summs[0]["slo"]["name"]],
                                                       "slo_relaxed")
                                if valid and summs[0]["slo"]["name"] in metrics.RELAXED_SLOS else None),
            "relaxed_backfilled": any(m["run_id"] in backfilled for m, _, _ in items),
            "chrf_pp": _stat([_get(q, ("all", "chrf_pp")) for _, _, q in items]),
            "bleu": _stat([_get(q, ("all", "bleu")) for _, _, q in items]),
            "chrf_pp_measured": _stat([_get(q, ("measured", "chrf_pp")) for _, _, q in items]),
            "bleu_measured": _stat([_get(q, ("measured", "bleu")) for _, _, q in items]),
        }
        for name, path in KEYS.items():
            pt[name] = _stat([_get(s, path) for s in valid])
        points.append(pt)
    series = None
    for rd in run_dirs(exp_dir)[:1]:
        series = json.loads((rd / "meta.json").read_text())["config"].get("series")
    out = {"exp_id": exp_dir.name, "series": series or exp_dir.name,
           "n_runs": sum(p["n_runs"] for p in points), "points": points,
           "convention": "per point: median and min-max over repeats with valid send lag (SPEC 7.1)"}
    sw = exp_dir / "sweep.json"
    if sw.exists():
        s = json.loads(sw.read_text())
        if "method" in s and s["method"].startswith("censored"):  # v1.4 censored strict test
            out["censored_strict"] = {k: s.get(k) for k in ("tier", "censored", "label", "rate_rps",
                                                            "median_ttft_p95_s", "run_ids", "runs")}
        else:
            out["sweep"] = {k: s.get(k) for k in ("tier", "censored", "capacity_rps", "capacity_users",
                                                  "bracket_rps", "bracket_users", "note")}
            out["sweep"]["tier"] = out["sweep"]["tier"] or "strict"  # pre-v1.4 sweeps searched the strict tier
    swr = exp_dir / "sweep-relaxed.json"  # v1.6 (runner.RELAXED_SWEEP_FILE): the same runs judged at the relaxed tier
    if swr.exists():
        s = json.loads(swr.read_text())
        out["sweep_relaxed"] = {k: s.get(k) for k in ("tier", "censored", "capacity_rps", "capacity_users",
                                                      "bracket_rps", "bracket_users", "note")}
    return out


def write_aggregate(exp_dir: Path) -> Path:
    agg = aggregate_experiment(exp_dir)
    p = Path(exp_dir) / "aggregate.json"
    p.write_text(json.dumps(agg, indent=2, ensure_ascii=False) + "\n")
    return p
