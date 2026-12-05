# ruff: noqa: E501  (an evidence printer: long format lines are fine)
"""Evidence for docs/analysis/P5-engine-quant.md: every derived P5 number comes from here, from files under results/.

    .venv/bin/python docs/analysis/p5_evidence.py > docs/analysis/P5-engine-quant-evidence.txt

Reads only committed results (run directories, sweep.json, roofs.json, hta/). Medians are over the 3 repeats of an
experiment (SPEC 7.1); `identical` = share of the 265 test samples whose output text equals the P3 reference run's
(`p3-baseline-svc/20261109T184653-9bc91b5`), the control used in the P4 note (SPEC 5.4 / P4-AC5 style).
"""

from __future__ import annotations

import glob
import gzip
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
P3_REF = R / "p3-baseline-svc" / "20261109T184653-9bc91b5"
P4_ROOF_ID = "p4-roofs/20261110T064938-7af9183"


def load(p: Path):
    return json.loads(p.read_text())


def recs(rd: Path) -> list[dict]:
    p = rd / "requests.jsonl"
    if p.exists():
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    with gzip.open(rd / "requests.jsonl.gz", "rt") as f:
        return [json.loads(x) for x in f if x.strip()]


def runs(exp: str) -> list[Path]:
    return sorted(p for p in (R / exp).glob("*") if (p / "summary.json").exists())


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def hit_rate(s: dict):
    """vLLM reports -1 when prefix caching is off (V0 gauge); that is 'not applicable', not a rate."""
    h = ((s.get("backend") or {}).get("server_facts") or {}).get("prefix_cache_hit_rate")
    return None if h is None or h < 0 else h


def section(t: str) -> None:
    print(f"\n== {t}")


def cards(roofs_exp: str = "p5-roofs", label: str = "session 1 = p5a") -> None:
    section(f"cards and roofs (SPEC 7.2/8.4); {label}, one card")
    for p in sorted(glob.glob(str(R / roofs_exp / "*" / "roofs.json"))):
        d = load(Path(p))
        m = load(Path(p).with_name("meta.json"))
        r = d["roofs"]
        sizes = {k: round(v["tflops"]["median"], 1) for k, v in d["matmul"].items()}
        print(f"{Path(p).parent.name}: card {m['hardware']['backend_gpu']['uuid'][:12]}  copy {r['bandwidth_gbps']:.1f} GB/s"
              f"  read {r['read_bandwidth_gbps']:.1f}  matmul TFLOP/s {sizes}  busy SM clock {d['gpu']['sm_clock_mean_mhz']:.0f} MHz"
              f"  power {d['gpu']['power_mean_w']:.0f} W")
    if roofs_exp == "p5-roofs":
        print(f"(P4 session roofs for the O1 comparison: {P4_ROOF_ID}: copy 235.4 GB/s, matmul 41.8/20.7/21.4)")


def server_facts() -> None:
    section("vLLM server facts (P5-AC1), run p5-vllm-bringup, first repeat")
    rd = runs("p5-vllm-bringup")[0]
    s, m = load(rd / "summary.json"), load(rd / "meta.json")
    fa, lg = s["backend"]["server_facts"], s["backend"]["server_log"]
    print(f"run {rd.name}; server stack {m['server_versions']}; measurement stack torch {m['versions']['torch']}")
    for k in ("gpu_blocks", "block_size", "kv_capacity_tokens", "gpu_memory_utilization", "max_num_seqs", "max_model_len",
              "chunked_prefill", "chunked_prefill_source", "enable_prefix_caching", "cuda_graphs", "served_decoding"):
        print(f"  {k}: {fa[k]}")
    print(f"  memory_gib (vLLM budget): {lg['memory_gib']}")
    print(f"  max_concurrency: {lg['max_concurrency']}  cuda_graph: {lg['cuda_graph']}  init_engine_s: {lg['init_engine_s']}")
    print(f"  kernel/backend lines: {lg['kernel_lines']}")
    print(f"  healthy after (s), all P5a runs: {sorted({round(load(r / 'meta.json')['backend_state']['detail'] and float(load(r / 'meta.json')['backend_state']['detail'].split('healthy ')[1].split(' s')[0]), 0) for r in runs('p5-fp16-svc')})}")


def svc_table(exps=("p5-fp16-svc", "p5-fp16pc-svc")) -> None:
    section("batch-1 service-time runs (back to back): TTFT, TPOT, ITL, quality, hit rate (median of 3 runs)")
    ref = {r["sample_id"]: r["output_text"] for r in recs(P3_REF) if not r["warmup"]}
    refq = load(P3_REF / "quality.json")["measured"]
    refs = load(P3_REF / "summary.json")
    print(f"P3 reference {P3_REF.name}: chrF++ {refq['chrf_pp']:.3f} BLEU {refq['bleu']:.3f} n_out mean {refs['output_len']['mean']:.1f} "
          f"cap-hit {refs['cap_hit']['rate']:.3f}; baseline TPOT p50 {refs['latency']['tpot_s']['p50'] * 1e3:.1f} ms, TTFT p50 "
          f"{refs['latency']['ttft_s']['p50'] * 1e3:.0f} ms")
    for exp in exps:
        rs = runs(exp)
        rows = {"ttft_p50": [], "tpot_p50": [], "itl_p50": [], "e2e_p50": [], "n_out": [], "cap": [], "chrf": [], "bleu": [], "ident": [],
                "hit": [], "step_fast_ms": [], "slow_frac": []}
        for rd in rs:
            s, q = load(rd / "summary.json"), load(rd / "quality.json")["measured"]
            L = s["latency"]
            rows["ttft_p50"].append(L["ttft_s"]["p50"] * 1e3)
            rows["tpot_p50"].append(L["tpot_s"]["p50"] * 1e3)
            rows["itl_p50"].append(L["itl_s"]["p50"] * 1e3)
            rows["e2e_p50"].append(L["e2e_s"]["p50"])
            rows["n_out"].append(s["output_len"]["mean"])
            rows["cap"].append(s["cap_hit"]["rate"])
            rows["chrf"].append(q["chrf_pp"])
            rows["bleu"].append(q["bleu"])
            R_ = [r for r in recs(rd) if not r["warmup"] and r["status"] == "ok"]
            rows["ident"].append(sum(r["output_text"] == ref.get(r["sample_id"]) for r in R_) / len(R_))
            rows["hit"].append(hit_rate(s))
            gaps = np.concatenate([np.diff(r["chunk_times_ns"][1:]) / 1e6 for r in R_])
            rows["step_fast_ms"].append(float(np.median(gaps[gaps < 70])))
            rows["slow_frac"].append(float((gaps > 80).mean()))
        print(f"{exp} runs {[r.name for r in rs]}")
        for k, v in rows.items():
            print(f"   {k}: median {f(med(v), 3)}  (runs {[round(x, 3) if x is not None else None for x in v]})")


def sat_table(exps=("p5-fp16-sat", "p5-fp16pc-sat")) -> None:
    section("saturation runs: 265 requests offered at 16 req/s, run to completion (not a latency point)")
    for exp in exps:
        for rd in runs(exp):
            s = load(rd / "summary.json")
            L = s["latency"]
            print(f"{exp} {rd.name}: achieved {s['achieved_rps']:.2f} req/s, {s['output_tokens_per_s']:.0f} out tok/s, P50 TTFT "
                  f"{L['ttft_s']['p50']:.2f} s, P95 TTFT {L['ttft_s']['p95']:.2f} s, P95 TPOT {L['tpot_s']['p95'] * 1e3:.0f} ms, "
                  f"send-lag P99 {s['send_lag_ms']['p99']:.2f} ms valid {s['send_lag_ms']['valid']}, hit "
                  f"{hit_rate(s)}")


def sweeps(exps=("p5-fp16-sweep-strict", "p5-fp16-sweep-relaxed", "p5-fp16pc-sweep-strict", "p5-fp16pc-sweep-relaxed")) -> None:
    section("capacity sweeps (SPEC 7.3): per probe point, median over the point's repeats")
    for exp in exps:
        sj = R / exp / "sweep.json"
        print(f"{exp}:")
        if sj.exists():
            d = load(sj)
            print(f"   capacity {d['capacity_rps']} req/s = {d['capacity_users']} users, bracket {d['bracket_rps']}, tier {d.get('tier')}, "
                  f"censored {d.get('censored')}, note {d.get('note')}")
        else:
            print("   NO sweep.json: the sweep stopped with an error (see results/kaggle-logs/p5a-*.log)")
        by_rate: dict[float, list] = {}
        for rd in runs(exp):
            m, s = load(rd / "meta.json"), load(rd / "summary.json")
            by_rate.setdefault(m["offered_rps"], []).append((rd, s))
        for rate, lst in sorted(by_rate.items()):
            ss = [s for _, s in lst]
            hit = [hit_rate(s) for s in ss]
            print(f"   {rate:>5g} req/s ({10 * rate:>5g} users): {len(ss)} run(s); P95 TTFT {[round(s['latency']['ttft_s']['p95'], 3) for s in ss]} s, "
                  f"P95 TPOT {[round(s['latency']['tpot_s']['p95'] * 1e3, 1) for s in ss]} ms, send-lag P99 "
                  f"{[round(s['send_lag_ms']['p99'], 1) for s in ss]} ms, valid {[s['send_lag_ms']['valid'] for s in ss]}, "
                  f"strict {[s['slo']['meets'] for s in ss]}, relaxed {[(s.get('slo_relaxed') or {}).get('meets') for s in ss]}, "
                  f"P50 TTFT {round(med([s['latency']['ttft_s']['p50'] for s in ss]) * 1e3)} ms, hit {[round(h, 3) for h in hit if h is not None] or 'n/a (prefix caching off)'}, "
                  f"out tok/s {round(med([s['output_tokens_per_s'] for s in ss]))}")


def telemetry(exps=("p5-fp16-svc", "p5-fp16pc-svc", "p5-fp16-sweep-strict", "p5-fp16pc-sweep-strict", "p5-fp16pc-sat")) -> None:
    section("GPU clocks while busy (telemetry gpu.csv, util > 90 %), throttle reason bit 4 = SW power cap")
    import pandas as pd

    for exp in exps:
        for rd in runs(exp)[:1]:
            p = rd / "gpu.csv"
            d = pd.read_csv(p if p.exists() else rd / "gpu.csv.gz")
            d = d[(d["device"] == 0) & (d["gpu_util_pct"] > 90)]
            print(f"{exp} {rd.name}: n {len(d)} SM clock median {d['sm_clock_mhz'].median():.0f} MHz (IQR {d['sm_clock_mhz'].quantile(.25):.0f}-"
                  f"{d['sm_clock_mhz'].quantile(.75):.0f}), power {d['power_w'].median():.0f} W, temp {d['temp_c'].median():.0f} C, "
                  f"throttle {d['throttle_reasons'].value_counts().to_dict()}")


def profile(exp: str = "p5-fp16pc-profile") -> None:
    rate = load(runs(exp)[0] / "meta.json")["offered_rps"]
    section(f"HTA of the profiled runs ({exp}, {rate:g} req/s offered, 2 s window); evidence only")
    import pandas as pd

    for rd in runs(exp):
        d = rd / "hta"
        t = pd.read_csv(d / "temporal_breakdown.csv").iloc[0]
        i = pd.read_csv(d / "idle_time_breakdown.csv")
        kb = load(d / "kernel_busy.json")
        k = next(iter(kb.values()))
        print(f"{rd.name}: idle {t['idle_time_pctg']:.1f} % compute {t['compute_time_pctg']:.1f} % non-compute {t['non_compute_time_pctg']:.2f} %; "
              f"idle by cause {dict(zip(i['idle_category'], i['idle_time_ratio'], strict=True))}; own busy_frac {k['busy_frac']:.3f}, "
              f"n_kernels {k['n_kernels']}, kernel median {k['kernel_dur_us_median']:.1f} us, CPU kernel-launch calls "
              f"{k['n_kernel_launch_calls']} ({k['n_kernel_launch_calls'] / k['n_kernels']:.2f} per kernel; < 1 = CUDA-graph replays)")
        kt = pd.read_csv(d / "kernel_breakdown.csv")
        print("   kernel_breakdown.csv columns:", list(kt.columns))
        num = [c for c in kt.columns if "sum" in c.lower() or "time" in c.lower() or "dur" in c.lower()]
        if num:
            top = kt.sort_values(num[0], ascending=False).head(5)
            print("   top kernels by", num[0], "(us):", [(str(r.iloc[0])[:70], round(float(r[num[0]]))) for _, r in top.iterrows()])
            tot = float(kt[num[0]].sum())
            print("   share of kernel time:", [(str(r.iloc[0])[:60], f"{100 * float(r[num[0]]) / tot:.1f} %") for _, r in top.iterrows()])


# ---------------------------------------------------------------- session 2 (p5b): one card, all pairs
P5B_SVC = ("p5b-fp16pc-svc", "p5b-int4pc-svc", "p5b-hf-svc")
P5B_SAT = ("p5b-fp16-sat", "p5b-fp16pc-sat", "p5b-int4pc-sat", "p5b-fp16pc-chk-sat", "p5b-fp16-chk-sat")
P5B_SWEEPS = tuple(f"p5b-{c}-sweep-{t}" for c in ("fp16", "fp16pc", "int4pc", "fp16pc-chk", "fp16-chk") for t in ("strict", "relaxed"))
IDLE_NVML_MB = 448  # NVML "used" on an idle T4 (P2 Kaggle smoke env log), subtracted in memory breakdowns
REF_NOUT, REF_CAP = 69.0, 0.0  # SPEC 5.4 reference, p3-baseline-svc (printed by svc_table)


def server_facts_p5b() -> None:
    section("vLLM server facts per session-2 configuration (P5-AC1/AC3), first run of each experiment")
    for exp in ("p5b-fp16-sweep-strict", "p5b-fp16pc-svc", "p5b-int4pc-svc", "p5b-fp16pc-chk-sweep-strict", "p5b-fp16-chk-sweep-strict"):
        rd = runs(exp)[0]
        s, m = load(rd / "summary.json"), load(rd / "meta.json")
        fa, lg = s["backend"]["server_facts"], s["backend"]["server_log"]
        print(f"{exp} {rd.name}: quantization {fa['quantization']}, prefix cache {fa['enable_prefix_caching']}, chunked {fa['chunked_prefill']}, "
              f"cuda_graphs {fa['cuda_graphs']}, gpu_memory_utilization {fa['gpu_memory_utilization']}, max_num_seqs {fa['max_num_seqs']}, "
              f"max_model_len {fa['max_model_len']}, KV {fa['gpu_blocks']} blocks = {fa['kv_capacity_tokens']} tokens")
        print(f"   memory_gib {lg['memory_gib']}; cuda_graph {lg['cuda_graph']}; served decoding {fa.get('served_decoding') or lg['sampling_defaults']}")
        print(f"   kernel/backend lines {lg['kernel_lines']}; chunked line {lg['chunked_prefill_line']}")
        if exp == "p5b-int4pc-svc":
            print(f"   INT4 model {m['models']}")
    print(f"server stack {load(runs('p5b-int4pc-svc')[0] / 'meta.json')['server_versions']}")


def memory_p5b() -> None:
    section(f"memory (F4 source): vLLM's own budget split + NVML peak on the backend GPU minus the idle {IDLE_NVML_MB} MB")
    import pandas as pd

    for exp in ("p5b-fp16pc-svc", "p5b-int4pc-svc", "p5b-fp16pc-sweep-strict", "p5b-int4pc-sweep-strict"):
        peaks = []
        for rd in runs(exp):
            p = rd / "gpu.csv"
            d = pd.read_csv(p if p.exists() else rd / "gpu.csv.gz")
            dev = load(rd / "meta.json")["hardware"]["backend_gpu"]["index"]
            peaks.append(float(d[d["device"] == dev]["mem_used_mb"].max()))
        mg = load(runs(exp)[0] / "summary.json")["backend"]["server_log"]["memory_gib"]
        print(f"{exp}: vLLM weights {mg['weights']} GiB, KV {mg['kv_cache']} GiB, activation peak {mg['activation_peak']} GiB, non-torch "
              f"{mg['non_torch']} GiB, budget {mg['budget']} of {mg['total_gpu']} GiB; NVML peak per run {peaks} MB, minus idle -> "
              f"{[round((x - IDLE_NVML_MB) / 1024, 2) for x in peaks]} GiB")


def decode_concurrency() -> None:
    section("TPOT vs concurrent decoding streams (client timestamps): N = sum(t_last - t_first) / window, per sweep run")
    for cfg in ("fp16", "fp16pc", "int4pc", "fp16pc-chk", "fp16-chk"):
        pts = []
        for t in ("strict", "relaxed"):
            for rd in runs(f"p5b-{cfg}-sweep-{t}"):
                R_ = [r for r in recs(rd) if not r["warmup"] and r["status"] == "ok"]
                t0 = min(r["t_send_ns"] for r in R_)
                t1 = max(r["t_last_ns"] for r in R_)
                n = sum(r["t_last_ns"] - r["t_first_ns"] for r in R_) / (t1 - t0)
                s = load(rd / "summary.json")
                pts.append((load(rd / "meta.json")["offered_rps"], n, s["latency"]["tpot_s"]["p50"] * 1e3))
        pts.sort()
        a = np.array([[1.0, p[1]] for p in pts])
        y = np.array([p[2] for p in pts])
        (c0, c1), *_ = np.linalg.lstsq(a, y, rcond=None)
        print(f"{cfg}: fit TPOT_p50 = {c0:.1f} ms + {c1:.2f} ms x N over {len(pts)} runs (N {min(p[1] for p in pts):.1f}-{max(p[1] for p in pts):.1f})")
        by = {}
        for rate, n, tp in pts:
            by.setdefault(rate, []).append((n, tp))
        print("   per rate: " + "; ".join(f"{r:g} req/s N {med([x[0] for x in v]):.1f} TPOT p50 {med([x[1] for x in v]):.1f} ms" for r, v in sorted(by.items())))


def horizon_check() -> None:
    section("finite-horizon check at the bracket points (n = 225): measured requests split by send time into first/second half")
    for cfg in ("fp16", "fp16pc", "int4pc", "fp16pc-chk", "fp16-chk"):
        d = load(R / f"p5b-{cfg}-sweep-strict" / "sweep.json")
        for rate in d["bracket_rps"]:
            out = []
            for p in d["points"]:
                if p["rate_rps"] != rate:
                    continue
                for rid in p["run_ids"]:
                    R_ = sorted((r for r in recs(R / f"p5b-{cfg}-sweep-strict" / rid) if not r["warmup"] and r["status"] == "ok"),
                                key=lambda r: r["t_send_ns"])
                    h = len(R_) // 2

                    def p95_tpot(xs):
                        v = [(r["t_last_ns"] - r["t_first_ns"]) / (r["n_out"] - 1) / 1e6 for r in xs if r["n_out"] >= 2]
                        return float(np.percentile(v, 95))

                    out.append((round(p95_tpot(R_[:h]), 1), round(p95_tpot(R_[h:]), 1)))
            print(f"p5b-{cfg}-sweep-strict {rate:g} req/s: P95 TPOT (first half, second half) ms per run {out}")


def kv_usage() -> None:
    section("KV cache use at the bracket points: max of vLLM's 5 s log lines ('GPU KV cache usage', 'Running') per run")
    import re

    pat = re.compile(r"Running: (\d+) reqs.*GPU KV cache usage: ([\d.]+)%")
    for cfg in ("fp16", "fp16pc", "int4pc", "fp16pc-chk", "fp16-chk"):
        d = load(R / f"p5b-{cfg}-sweep-strict" / "sweep.json")
        for p in d["points"]:
            if p["rate_rps"] not in d["bracket_rps"]:
                continue
            vals = []
            for rid in p["run_ids"]:
                m = [pat.search(x) for x in (R / f"p5b-{cfg}-sweep-strict" / rid / "server.log").read_text(errors="replace").splitlines()]
                m = [x for x in m if x]
                vals.append((max(int(x.group(1)) for x in m), max(float(x.group(2)) for x in m)) if m else None)
            print(f"p5b-{cfg}-sweep-strict {p['rate_rps']:g} req/s: (max running, max KV usage %) per run {vals}")


def int4_guard() -> None:
    section("INT4 output-length guard (SPEC 5.4) and outputs vs the P3 reference")
    ref = {r["sample_id"]: r["output_text"] for r in recs(P3_REF) if not r["warmup"]}
    for exp in ("p5b-int4pc-svc", "p5b-fp16pc-svc"):
        rd = runs(exp)[0]
        s = load(rd / "summary.json")
        R_ = [r for r in recs(rd) if not r["warmup"] and r["status"] == "ok"]
        diff = [r for r in R_ if r["output_text"] != ref.get(r["sample_id"])]
        print(f"{exp} {rd.name}: n_out mean {s['output_len']['mean']:.1f} (ref {REF_NOUT}, {100 * (s['output_len']['mean'] / REF_NOUT - 1):+.1f} %), "
              f"cap-hit {s['cap_hit']['rate']:.3f} (ref {REF_CAP}), outputs identical to P3 {1 - len(diff) / len(R_):.3f}")
        if exp == "p5b-int4pc-svc" and diff:
            r = sorted(diff, key=lambda r: r["sample_id"])[0]
            print(f"   example {r['sample_id']}:\n     P3   : {ref[r['sample_id']]}\n     INT4 : {r['output_text']}")
    prs = [load(rd / "summary.json") for e in ("p5b-int4pc-sweep-strict", "p5b-int4pc-sweep-relaxed") for rd in runs(e)]
    print(f"INT4 sweep runs: n_out mean {min(s['output_len']['mean'] for s in prs):.1f}-{max(s['output_len']['mean'] for s in prs):.1f}, "
          f"cap-hit max {max(s['cap_hit']['rate'] for s in prs):.3f} over {len(prs)} runs")


def batch_time(batch: str = "p5b") -> None:
    section(f"{batch} wall time from the batch log (≈ GPU time; the student reads the quota page)")
    log = sorted((R / "kaggle-logs").glob(f"{batch}-*.log"))[0]
    lines = log.read_text().splitlines()
    start = lines[lines.index("== date") + 1]
    stamps = [ln.split()[1] for ln in lines if ln.startswith("==== ") and ln.split()[1].count(":") == 2]
    rcs = [ln for ln in lines[lines.index(f"==== batch {batch} summary"):] if ln.startswith("rc=")]
    print(f"{log.name}: start {start}, last step started {stamps[-1]} UTC; {len(rcs)} batch lines in the summary, "
          f"non-zero rc: {[ln for ln in rcs if not ln.startswith('rc=0')]}")


def forward_summary(exps) -> None:
    section("per-forward GPU breakdown of the profiled runs (hta/forward_breakdown.csv, from the traces by llmserve analyze; "
            "decode rows padded to the CUDA-graph size in pure-decode steps)")
    import csv

    for exp in exps:
        for rd in runs(exp):
            p = rd / "hta" / "forward_breakdown.csv"
            if not p.exists():
                print(f"{exp} {rd.name}: no forward_breakdown.csv")
                continue
            rows = list(csv.DictReader(p.open()))
            tot = sum(float(r["busy_us"]) for r in rows)
            parts = []
            for kind in ("decode", "prefill", "mixed"):
                v = [r for r in rows if r["kind"] == kind]
                if v:
                    parts.append(f"{kind} n {len(v)}, GPU busy median {med([float(r['busy_us']) for r in v]) / 1e3:.1f} ms, "
                                 f"decode rows median {med([int(r['decode_rows']) for r in v]):.0f}, tokens median "
                                 f"{med([int(r['n_tokens']) for r in v]):.0f}, share of busy {sum(float(r['busy_us']) for r in v) / tot:.2f}")
            cat = {k: sum(float(r[f"{k}_us"]) for r in rows) / tot for k in ("gemm", "attn", "other")}
            print(f"{exp} {rd.name}: {len(rows)} forwards in {sum(float(r['gpu_span_us']) for r in rows) / 1e3:.0f} ms; " + "; ".join(parts)
                  + f"; GPU busy by category: gemm {cat['gemm']:.3f}, attention {cat['attn']:.3f}, other {cat['other']:.3f}")


def main() -> None:
    print("P5 evidence (session 1 = p5a, session 2 = p5b, session 3 = p5c). Generated by docs/analysis/p5_evidence.py from results/ only.")
    print("\n######## SESSION 1 (p5a), card GPU-1d5582f7")
    cards()
    server_facts()
    svc_table()
    sat_table()
    sweeps()
    telemetry()
    profile()
    print("\n######## SESSION 2 (p5b), one card for every pair (SPEC 7.2 v1.5)")
    batch_time()
    cards("p5b-roofs", "session 2 = p5b")
    server_facts_p5b()
    memory_p5b()
    svc_table(P5B_SVC)
    int4_guard()
    sat_table(P5B_SAT)
    sweeps(P5B_SWEEPS)
    decode_concurrency()
    horizon_check()
    kv_usage()
    telemetry(("p5b-fp16pc-svc", "p5b-int4pc-svc", "p5b-hf-svc", "p5b-fp16-sweep-strict", "p5b-fp16pc-sweep-strict", "p5b-int4pc-sweep-strict",
               "p5b-fp16pc-chk-sweep-strict"))
    profile("p5b-fp16pc-profile")
    profile("p5b-int4pc-profile")
    forward_summary(("p5b-fp16pc-profile", "p5b-int4pc-profile"))
    print("\n######## SESSION 3 (p5c), profiles of the best configuration with a same-card anchor (SPEC 7.2 v1.5)")
    batch_time("p5c")
    cards("p5c-roofs", "session 3 = p5c")
    telemetry(("p5c-fp16pc-profile", "p5c-fp16pc-chk-profile", "p5c-fp16pc-chk-profile-r16"))
    for e in ("p5c-fp16pc-profile", "p5c-fp16pc-chk-profile", "p5c-fp16pc-chk-profile-r16"):
        profile(e)
    forward_summary(("p5c-fp16pc-profile", "p5c-fp16pc-chk-profile", "p5c-fp16pc-chk-profile-r16"))


if __name__ == "__main__":
    sys.exit(main())
