"""P6-AC0(b) client A/B (spec v1.6, ADR-013; closes P5 verifier note 2): httpx (1 process, the P2-P4 client restored
verbatim) vs aiohttp (2 workers, the P5 client) on the same trace against the same fake server, 3 runs each.

    .venv/bin/python -u docs/analysis/p6_client_ab.py run [SET] [FIRST_REP]   # 6 runs, alternating clients
    .venv/bin/python docs/analysis/p6_client_ab.py compare [SET]   # -> docs/analysis/P6-client-<SET>-evidence.txt

SET = ``ab`` (8 req/s, ~36 streams: the AC0(b) check) or ``ab2`` (2 req/s, ~9 streams: tests the explanation of the
8 req/s TTFT gap: the per-chunk parse cost x the burst size, which should shrink with concurrency).

Criterion (PHASES P6-AC0(b)): the median over the 3 runs of P50 and P95 of TTFT and TPOT agree within +-2 % or
+-1 ms, whichever is larger, and send lag is valid (P99 <= 10 ms) for every run. Runs alternate between the clients
so a slow drift of the M1 (thermal state, background load) affects both alike.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from llmserve import config, runner  # noqa: E402

SETS = {k: {c: f"configs/experiments/p6/p6-{k}-{c}.yaml" for c in ("httpx", "aiohttp")} for k in ("ab", "ab2")}
EXPS = SETS["ab"]
STATS = [("ttft_s", "p50"), ("ttft_s", "p95"), ("tpot_s", "p50"), ("tpot_s", "p95")]
OUT = ROOT / "docs" / "analysis" / "P6-client-ab-evidence.txt"


def out_path(name: str) -> Path:
    return OUT if name == "ab" else ROOT / "docs" / "analysis" / f"P6-client-{name}-evidence.txt"


def run(start_rep: int = 0, name: str = "ab") -> None:
    exps = {k: config.load_experiment(ROOT / v) for k, v in SETS[name].items()}
    for rep in range(start_rep, start_rep + 3):
        order = ["httpx", "aiohttp"] if rep % 2 == 0 else ["aiohttp", "httpx"]
        for name in order:
            runner.run_once(exps[name], repeat=rep, notes=f"client A/B (P6-AC0b) repeat {rep + 1}, order {order}")


# src files a text-mode fake-backend run never imports (speech path, figures): a dirty copy cannot affect the run
OFF_PATH = ("src/llmserve/gateway/", "src/llmserve/asr/", "src/llmserve/analysis/figures.py",
            "src/llmserve/analysis/figure_specs.py")


def runs(exp_id: str, trace_id: str) -> list[dict]:
    out = []
    for rd in sorted((ROOT / "results" / exp_id).iterdir()):
        if not (rd / "summary.json").exists():
            continue
        meta = json.loads((rd / "meta.json").read_text())
        if meta["trace_id"] == trace_id:
            s = json.loads((rd / "summary.json").read_text())
            s["_run_path_dirty"] = [p for p in meta.get("git_dirty_paths") or []
                                    if p.startswith("src/") and not p.startswith(OFF_PATH)]
            out.append(s)
    return out


def medians(data: dict, keep) -> dict:
    return {(metric, q): {k: statistics.median(s["latency"][metric][q] for s in ss if keep(s))
                          for k, ss in data.items()} for metric, q in STATS}


def compare(name: str = "ab") -> int:
    exps = {k: config.load_experiment(ROOT / v) for k, v in SETS[name].items()}
    trace_id = Path(exps["httpx"].workload.trace).stem
    assert trace_id == Path(exps["aiohttp"].workload.trace).stem, "the A/B needs the same trace"
    data = {k: runs(e.exp_id, trace_id) for k, e in exps.items()}
    lines = [f"P6-AC0(b) client A/B ({name}): trace {trace_id}, server configs/backends/fake_stepped_ab.yaml "
             "(M1, fake backend)",
             "criterion: |median(aiohttp) - median(httpx)| <= max(2 % of httpx, 1 ms) for P50/P95 TTFT and TPOT; "
             "the medians use the runs with valid send lag (>= 3 per client)", ""]
    ok = True
    for k, ss in data.items():
        lines.append(f"{k}: {len(ss)} runs")
        for s in ss:
            lat, lag = s["latency"], s["send_lag_ms"]
            lines.append(f"  {s['run_id']}: TTFT P50 {1e3 * lat['ttft_s']['p50']:.2f} P95 "
                         f"{1e3 * lat['ttft_s']['p95']:.2f} ms; TPOT P50 {1e3 * lat['tpot_s']['p50']:.2f} P95 "
                         f"{1e3 * lat['tpot_s']['p95']:.2f} ms; send lag P99 {lag['p99']:.2f} ms "
                         f"({'valid' if lag['valid'] else 'INVALID'}); ok {s['n_ok']}/{s['n_measured']}; "
                         f"max loop stall {(s.get('client') or {}).get('max_stall_ms')} ms; "
                         f"drift P95 TPOT {1e3 * s['drift']['first_half']['tpot_p95_s']:.2f} -> "
                         f"{1e3 * s['drift']['second_half']['tpot_p95_s']:.2f} ms")
            ok &= (not lag["valid"]) or s["n_ok"] == s["n_measured"]
        n_valid = sum(1 for s in ss if s["send_lag_ms"]["valid"])
        lines.append(f"  valid runs: {n_valid} (invalid runs are kept and listed, never used: SPEC 7.1)")
        if n_valid < 3:
            ok = False
            lines.append("  FEWER THAN 3 VALID RUNS")
    lines.append("")
    gaps = {}
    for metric, q in STATS:
        h = statistics.median(s["latency"][metric][q] for s in data["httpx"] if s["send_lag_ms"]["valid"])
        a = statistics.median(s["latency"][metric][q] for s in data["aiohttp"] if s["send_lag_ms"]["valid"])
        tol = max(0.02 * h, 0.001)
        within = abs(a - h) <= tol
        gaps[metric] = max(gaps.get(metric, 0.0), abs(a - h))
        ok &= within
        lines.append(f"{metric[:-2].upper()} {q.upper()}: httpx {1e3 * h:.3f} ms, aiohttp {1e3 * a:.3f} ms, diff "
                     f"{1e3 * (a - h):+.3f} ms ({100 * (a / h - 1):+.2f} %), tolerance ±{1e3 * tol:.3f} ms -> "
                     f"{'within' if within else 'OUTSIDE'}")
    lines += ["", f"VERDICT: {'PASS' if ok else 'FAIL (report and explain the gap)'}"]
    dirty = [s["run_id"] for ss in data.values() for s in ss if s["send_lag_ms"]["valid"] and s["_run_path_dirty"]]
    if dirty:  # sensitivity: runs recorded while a run-path src file was being edited (meta.json git_dirty_paths)
        keep = lambda s: s["send_lag_ms"]["valid"] and not s["_run_path_dirty"]  # noqa: E731
        counts = {k: sum(1 for s in ss if keep(s)) for k, ss in data.items()}
        lines += ["", "Sensitivity: without the valid runs whose dirty paths include run-path src files "
                  f"({', '.join(dirty)}); valid runs left: {counts}"]
        for (metric, q), m in medians(data, keep).items():
            d = m["aiohttp"] - m["httpx"]
            gaps[metric] = max(gaps[metric], abs(d))
            lines.append(f"  {metric[:-2].upper()} {q.upper()}: httpx {1e3 * m['httpx']:.3f} ms, aiohttp "
                         f"{1e3 * m['aiohttp']:.3f} ms, diff {1e3 * d:+.3f} ms")
    lines += [""] + margin_scan(gaps)
    out_path(name).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if ok else 1


BOUNDS = {"ttft_s": (1.0, 5.0), "tpot_s": (0.100,)}  # SPEC 5.3: strict and relaxed TTFT bounds, the TPOT bound


def margin_scan(gaps: dict) -> list[str]:
    """Could a client offset as large as this set's largest |diff| have flipped an SLO verdict in P2-P5? Every P2-P5
    run's P95 TTFT/TPOT against the SPEC 5.3 bounds: the closest run to each bound, and how many lie within the gap."""
    rows = []
    for f in sorted((ROOT / "results").glob("p[2-5]*/*/summary.json")):
        lat = json.loads(f.read_text()).get("latency") or {}
        if (lat.get("ttft_s") or {}).get("p95") is not None:
            rows.append((f"{f.parent.parent.name}/{f.parent.name}", lat))
    out = [f"Impact on P2-P5 verdicts: {len(rows)} P2-P5 run summaries scanned (P95 against the SPEC 5.3 bounds; "
           "an M1 fake-backend gap, applied as is)"]
    for metric, bounds in BOUNDS.items():
        g = gaps[metric]
        for b in bounds:
            d = sorted((abs(lat[metric]["p95"] - b), rid, lat[metric]["p95"]) for rid, lat in rows
                       if (lat.get(metric) or {}).get("p95") is not None)
            n_in = sum(1 for x in d if x[0] <= g)
            out.append(f"  P95 {metric[:-2].upper()} vs {b:g} s: largest A/B gap {1e3 * g:.3f} ms; runs within it: "
                       f"{n_in}; closest run {d[0][1]} at {d[0][2]:.4f} s ({1e3 * d[0][0]:.1f} ms away)")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("run", "compare"):
        sys.exit("usage: p6_client_ab.py run [SET] [FIRST_REP] | compare [SET]   (SET = ab or ab2; see the docstring)")
    name = sys.argv[2] if len(sys.argv) > 2 else "ab"
    if sys.argv[1] == "run":  # optional 3rd argument: first repeat index (a re-run after invalid runs)
        run(int(sys.argv[3]) if len(sys.argv) > 3 else 0, name)
    else:
        sys.exit(compare(name))
