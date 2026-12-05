"""P7 harness check (M1, fake backend): what our load balancer's extra local HTTP hop costs.

    .venv/bin/python docs/analysis/p7_lb_hop.py > docs/analysis/P7-lb-hop-evidence.txt

p7-lb-direct: client -> stepped fake server. p7-lb-1rep: client -> balancer (1 replica) -> the same server. Same trace
(8 req/s, 480 measured), same client (aiohttp, 2 workers). Only clean runs (git_dirty false) form the main table; the
first set (5 of 6 dirty: code edited while they ran) is listed for completeness."""

import json
import statistics
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "results"
KEYS = (("ttft_s", "p50"), ("ttft_s", "p95"), ("tpot_s", "p50"), ("tpot_s", "p95"))


def runs(exp):
    out = []
    for rd in sorted(p for p in (R / exp).iterdir() if p.is_dir()):
        s = json.loads((rd / "summary.json").read_text())
        m = json.loads((rd / "meta.json").read_text())
        out.append((rd.name, m["git_dirty"], s))
    return out


def row(name, dirty, s):
    lat = s["latency"]
    vals = "  ".join(f"{k[0][:4]} {k[1]} {lat[k[0]][k[1]] * 1e3:7.2f}" for k in KEYS)
    lag = s["send_lag_ms"]
    return f"  {name}  dirty={dirty!s:5}  send-lag P99 {lag['p99']:5.2f} ms valid={lag['valid']}  {vals} ms"


med = {}
for exp in ("p7-lb-direct", "p7-lb-1rep"):
    rs = runs(exp)
    print(f"{exp}: {len(rs)} runs")
    for r in rs:
        print(row(*r))
    clean = [s for _, d, s in rs if not d and s["send_lag_ms"]["valid"]]
    med[exp] = {k: statistics.median(s["latency"][k[0]][k[1]] for s in clean) for k in KEYS}
    print(f"  clean runs: {len(clean)}; medians: "
          + ", ".join(f"{k[0][:4]} {k[1]} {v * 1e3:.2f} ms" for k, v in med[exp].items()))
print("\nbalancer hop = 1rep - direct (medians of clean runs):")
for k in KEYS:
    d = (med["p7-lb-1rep"][k] - med["p7-lb-direct"][k]) * 1e3
    print(f"  {k[0][:4]} {k[1]}: {d:+.2f} ms")
