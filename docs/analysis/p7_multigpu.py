"""P7 multi-GPU evidence (Kaggle batches p7a-p7e): every number in docs/analysis/P7-multigpu.md comes from this
script's output (or from P7-lb-hop-evidence.txt for the balancer hop).

Reads only result files (summary.json, meta.json, sweep*.json, replay.json, roofs.json, allreduce.json,
profile_window.json, gpu.csv, server.log, hta/*, results/kaggle-logs/*) and, for section 6b, the uncommitted p7e
profiler traces (gitignored; unpacked from the student's p7e-traces.zip into
results/p7e-l-fp16tp2-profile-r1/<run>/traces/). Section 6b says so and is skipped when they are absent.
Writes nothing but stdout.
Usage: .venv/bin/python docs/analysis/p7_multigpu.py > docs/analysis/P7-multigpu-evidence.txt
"""

from __future__ import annotations

import bisect
import csv
import json
import re
import statistics as st
from pathlib import Path

from llmserve.analysis import figure_specs, figures
from llmserve.profiling import trace_analysis as ta

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"


def load(p: Path):
    return json.loads(p.read_text())


def runs(exp: str) -> list[Path]:
    d = RES / exp
    return sorted(p for p in d.iterdir() if p.is_dir() and (p / "meta.json").exists()) if d.is_dir() else []


def summ(rd: Path) -> dict:
    return load(rd / "summary.json")


def cards(rd: Path) -> str:
    h = load(rd / "meta.json").get("hardware") or {}
    gs = h.get("backend_gpus") or ([h["backend_gpu"]] if h.get("backend_gpu") else [])
    return " + ".join((g.get("uuid") or "?")[4:12] for g in gs) or "?"


def chrf(rd: Path):
    """chrF++ over the measured requests (warm-up excluded: the 265 test references), else over all requests."""
    q = load(rd / "quality.json")
    return (q.get("measured") or q.get("all") or {}).get("chrf_pp")


def dev_clocks(rds: list[Path]) -> str:
    """Busy SM clock per GPU: the range over runs of each device's mean clock in the measured window."""
    per: dict[str, list] = {}
    for rd in rds:
        for d, v in ((summ(rd).get("gpu") or {}).get("per_device") or {}).items():
            per.setdefault(d, []).append(v.get("sm_clock_mean_mhz"))
    if not per:
        return f"busy {rng([(summ(rd).get('gpu') or {}).get('sm_clock_mean_mhz') for rd in rds], 0)} MHz"
    return ", ".join(f"GPU{d} busy {rng(v, 0)} MHz" for d, v in sorted(per.items()))


def outlen(rds: list[Path]) -> str:
    """SPEC 5.4: cap-hit rate and mean n_out next to the P3 reference (cap-hit 0 %, n_out 69.0)."""
    ss = [summ(rd) for rd in rds]
    return (f"cap-hit {rng([(s.get('cap_hit') or {}).get('rate') for s in ss], 2, 100)} %, n_out mean "
            f"{rng([(s.get('output_len') or {}).get('mean') for s in ss], 1)}")


def f(x, nd=1, scale=1.0):
    return "-" if x is None else f"{x * scale:.{nd}f}"


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def rng(xs, nd=1, scale=1.0):
    xs = [x for x in xs if x is not None]
    return "-" if not xs else f"{min(xs) * scale:.{nd}f}-{max(xs) * scale:.{nd}f}"


def lat(s: dict, k: str, q: str = "p50"):
    return ((s.get("latency") or {}).get(k) or {}).get(q)


def section(t: str):
    print(f"\n## {t}\n")


# --- 1. sessions: cards, sustained test, roofs, GPU time by log ------------------------------------------------------

def sessions():
    section("1. Sessions: cards, SPEC 8.4 sustained test (start / end), roofs, wall time by log")
    for b in ("p7a", "p7b", "p7c", "p7d", "p7e"):
        rr = sorted((RES / f"{b}-roofs").glob("*/roofs.json"))
        if not rr:
            continue
        print(f"{b}:")
        per: dict[str, list] = {}
        for p in rr:
            r = load(p)
            for s in r.get("sustained") or []:
                per.setdefault(s["uuid"], []).append((s["sm_clock_mhz_p50"], s["tflops"], s["throttle_reasons"]))
            ro = r.get("roofs") or {}
            print(f"  roofs {p.parent.name}: " + ", ".join(f"{k} {f(v, 2)}" for k, v in ro.items()
                                                            if isinstance(v, (int, float))))
        for u, xs in per.items():
            print(f"  {u[:12]}: SM clock {' / '.join(f(x[0], 0) for x in xs)} MHz, "
                  f"{' / '.join(f(x[1], 2) for x in xs)} TFLOP/s, throttle {sorted({t for x in xs for t in x[2]})}")
        logs = sorted((RES / "kaggle-logs").glob(f"{b}-2026*.log"))
        for lg in logs:
            txt = lg.read_text(errors="replace")
            steps = [int(m) for m in re.findall(r"^rc=\d+ (\d+)s ", txt, re.MULTILINE)]
            acct = re.search(r"== kaggle account.*\n(.*)", txt)
            print(f"  log {lg.name}: {len(steps)} steps, sum {sum(steps)} s = {sum(steps) / 3600:.2f} h "
                  f"(setup and download excluded); account: {acct.group(1).strip() if acct else '?'}")


# --- 2. AC0: the one-card waterfall ------------------------------------------------------------------------------

def waterfall():
    section("2. AC0: one-card F5 waterfall (figure_specs.F5_STEPS_P7)")
    steps = figures.f5_resolve(RES, figure_specs.F5_STEPS_P7)
    if not steps:
        print("missing source experiments")
        return
    t = figures.f5_table(steps)
    for r in t["rows"]:
        def val(v):
            if "upper" in v:
                return f"< {v['upper']:g} (censored)"
            return f"{v['users']:.4g}" + (f" [{v['lo']:.4g}, {v['hi']:.4g}]" if "lo" in v else "") + f" ({v['how']})"

        def gain(g):
            return "-" if g is None else f"{g[0]:.3g}-{g[1]:.3g}"

        name = r["name"].replace("\n", " ")
        print(f"- {name} | card {r['card']} | busy {f(r['clock_mhz'], 0)} MHz\n"
              f"    strict {val(r['strict'])}\n    relaxed {val(r['relaxed'])}\n"
              f"    tokens/s {r['tok_s']:.4g} ({r['tok_how']})\n"
              f"    gain vs {r['ref']}: strict {gain(r['strict_gain'])}, relaxed {gain(r['relaxed_gain'])}, tok "
              f"{f(r['tok_gain'], 2)}; sources {r['sources']}")
    best = t["rows"][-1]["strict"]["users"]
    base = t["rows"][0]["strict"]["users"]
    print(f"headline strict ratio, one card: {best:.4g} / {base:.4g} = {best / base:.1f}x")
    print(f"sustained clock of {figure_specs.F5_P7_CARD[:12]}: "
          f"{figures.sustained_clocks(RES, figure_specs.F5_P7_ROOFS, figure_specs.F5_P7_CARD)} MHz (start, end)")
    svc = runs("p7a-baseline-svc")
    ss = [summ(rd) for rd in svc]
    print(f"baseline service time ({len(svc)} runs, card {cards(svc[0]) if svc else '?'}): TPOT P50 "
          f"{rng([lat(s, 'tpot_s') for s in ss], 1, 1e3)} ms, E2E mean "
          f"{rng([lat(s, 'e2e_s', 'mean') for s in ss], 3)} s, n_out mean "
          f"{rng([(s.get('output_len') or {}).get('mean') for s in ss], 1)}, chrF++ "
          f"{rng([chrf(rd) for rd in svc], 2)}")


def alongside():
    section("2b. AC0: earlier sessions' values alongside (cross-card; busy clock = F5 clock rule)")
    for label, spec in (("P5 session 2 (v1.5 protocol)", figure_specs.F5_STEPS_P5),
                        ("p6a re-check (60 s windows)", figure_specs.F5_STEPS)):
        steps = figures.f5_resolve(RES, spec) or []
        print(label + ":")
        for r in steps[2:]:
            v = r["strict"]
            print(f"  {r['name'].replace(chr(10), ' ')}: strict {f(v.get('users'), 3)} users, card {r['card']}, busy "
                  f"{f(r['clock_mhz'], 0)} MHz")
    sw = load(RES / "p6b-text-coloc-recheck" / "sweep.json")
    rs = runs("p6b-text-coloc-recheck")
    print(f"p6b best configuration at gmu 0.70 (p6b-text-coloc-recheck): {f(sw['capacity_users'], 4)} users, card "
          f"{cards(rs[0]) if rs else '?'}, busy {f(figures.sweep_busy_clock(RES, 'p6b-text-coloc-recheck'), 0)} MHz")
    print("(these sessions predate the SPEC 8.4 sustained test: the busy clock is the clock they have)")


def guard():
    section("2c. SPEC 5.4 output-length guard at every capacity point (P3 reference: cap-hit 0 %, n_out 69.0)")
    for exp in ("p7a-o1-dyn16-recheck", "p7a-fp16-recheck", "p7a-fp16pc-recheck", "p7a-int4pc-recheck",
                "p7a-fp16pc-chk-recheck", "p7b-l-fp16tp2-sweep", "p7b-l-int4-1rep-sweep", "p7b-l-int4-2rep-sweep",
                "p7b-s-best-1rep-sweep", "p7c-speech-split-sweep", "p7d-speech-split-recheck",
                "p7c-speech-coloc-recheck", "p7c-speech-coloc-mps-recheck"):
        sw = load(RES / exp / "sweep.json")
        pt = next(p for p in sw["points"] if p["rate_rps"] == sw["capacity_rps"])
        print(f"{exp} at {sw['capacity_rps']} req/s: {outlen([RES / exp / rid for rid in pt['run_ids']])}")
    for exp in ("p7a-baseline-svc", "p7b-l-fp16tp2-svc", "p7b-l-int4-1rep-svc"):
        print(f"{exp} (service time): {outlen(runs(exp))}")


# --- 3. AC2/AC4: capacities, scaling efficiency, batch-1 TPOT, memory ------------------------------------------

def capacities():
    section("3. AC2/AC4: multi-GPU capacities and scaling efficiency (figure_specs.F7)")
    t = figures.f7_table(RES, figure_specs.F7)
    if not t:
        print("missing source experiments")
        return
    for r in t["rows"]:
        print(f"- {r['group']}: {r['name']} | {r['gpus']} GPU(s), cards {r['card']} | "
              + (f">= {r['users']:.4g} users (open search: highest valid passing probe)" if r["lower_bound"] else
                 f"{r['users']:.4g} users, bracket {r['bracket']}")
              + ("" if r["efficiency"] is None else
                 f" | efficiency {'>= ' if r['efficiency_is_lower_bound'] else ''}{r['efficiency']:.3f}"))
    for u in ("GPU-9ece4097-d108-94a2-973c-4746f79d94a7", "GPU-f00129c2-5e57-af10-fd4e-197af74b32b9"):
        print(f"  p7b sustained clock {u[:12]}: {figures.sustained_clocks(RES, 'p7b-roofs', u)} MHz (start, end)")
    print("open LLM-S 2-replica search, every probe:")
    for rd in runs("p7b-s-best-2rep-sweep"):
        s = summ(rd)
        print(f"  {rd.name}: offered {load(rd / 'meta.json').get('offered_rps')} req/s, achieved "
              f"{f(s['achieved_rps'], 2)}, SLO meets {s['slo']['meets']}, send-lag P99 "
              f"{f(s['send_lag_ms']['p99'], 1)} ms valid {s['send_lag_ms']['valid']}")
    tp = next(r for r in t["rows"] if "TP=2" in r["name"])
    rep = next(r for r in t["rows"] if r["name"].startswith("INT4-AWQ, 2"))
    print(f"H6: TP=2 FP16 / 2 x INT4 replicas = {tp['users']:.4g} / {rep['users']:.4g} = "
          f"{tp['users'] / rep['users']:.2f}x")
    print("batch-1 service time and memory (vLLM log):")
    for exp in ("p7b-l-fp16tp2-svc", "p7b-l-int4-1rep-svc"):
        ss = [summ(rd) for rd in runs(exp)]
        if not ss:
            continue
        facts = ((ss[0].get("backend") or {}).get("server_log") or {})
        q = [chrf(rd) for rd in runs(exp)]
        print(f"  {exp}: TPOT P50 {rng([lat(s, 'tpot_s') for s in ss], 1, 1e3)} ms, n_out mean "
              f"{rng([(s.get('output_len') or {}).get('mean') for s in ss], 1)}, cap-hit "
              f"{rng([(s.get('cap_hit') or {}).get('rate') for s in ss], 3)}, chrF++ {rng(q, 2)}, "
              f"vLLM log {json.dumps({k: facts.get(k) for k in sorted(facts) if 'gib' in k or 'block' in k})}")


def little():
    section("3b. At the capacity point: concurrency by Little's law and time added per stream")
    print("L = achieved rate x E2E mean (mean requests in the system); slope = (TPOT P50 - batch-1 TPOT P50) / L")
    pairs = (("p7b-l-fp16tp2-sweep", "p7b-l-fp16tp2-svc"), ("p7b-l-int4-1rep-sweep", "p7b-l-int4-1rep-svc"),
             ("p7b-l-int4-2rep-sweep", "p7b-l-int4-1rep-svc"), ("p7b-s-best-1rep-sweep", None))
    for exp, svc in pairs:
        sw = load(RES / exp / "sweep.json")
        pt = next(p for p in sw["points"] if p["rate_rps"] == sw["capacity_rps"])
        ss = [summ(RES / exp / rid) for rid in pt["run_ids"]]
        b1 = med(lat(summ(rd), "tpot_s") for rd in runs(svc)) if svc else None
        ell = med(s["achieved_rps"] * lat(s, "e2e_s", "mean") for s in ss)
        tp50 = med(lat(s, "tpot_s") for s in ss)
        reps = 2 if "2rep" in exp else 1
        cap_rds = [RES / exp / rid for rid in pt["run_ids"]]
        print(f"{exp} at {sw['capacity_rps']} req/s ({len(ss)} runs): TPOT P50 {f(tp50, 1, 1e3)} ms, P95 "
              f"{f(med(lat(s, 'tpot_s', 'p95') for s in ss), 1, 1e3)} ms, TTFT P95 "
              f"{f(med(lat(s, 'ttft_s', 'p95') for s in ss), 0, 1e3)} ms, E2E mean "
              f"{f(med(lat(s, 'e2e_s', 'mean') for s in ss), 2)} s, L {f(ell, 1)} ({f(ell / reps, 1)} per replica)"
              + ("" if b1 is None else f", batch-1 TPOT {f(b1, 1, 1e3)} ms, slope "
                 f"{f((tp50 - b1) / (ell / reps), 2, 1e3)} ms per stream") + f"; {dev_clocks(cap_rds)}")


# --- 4. AC1: all-reduce microbenchmark ----------------------------------------------------------------------------

def allreduce():
    section("4. AC1: NCCL all-reduce microbenchmark (p7d-allreduce)")
    for p in sorted((RES / "p7d-allreduce").glob("*/allreduce.json")):
        r = load(p)
        print(f"{p.parent.name}: world {r['world']}, backend {r['backend']}, NCCL {r['nccl'].get('nccl_version')}, "
              f"transports {r['nccl'].get('transports')}, channels {r['nccl'].get('n_channels')}")
        m = re.search(r"GPU0\t X \t(\w+)", r["topology"].get("topo_m", ""))
        print(f"  topology GPU0-GPU1: {m.group(1) if m else '?'}; p2p {json.dumps(r['topology'].get('p2p'))[:200]}")
        for s in r["sizes"]:
            print(f"  {s['size_bytes']:>9} B: {s['s_per_op']['median'] * 1e6:8.1f} us, busbw "
                  f"{s['busbw_gbps']['median']:.2f} GB/s, correct {s['correct']}")


# --- 5. the p7e export failure ------------------------------------------------------------------------------------

def export_failure():
    section("5. p7e: trace export per run (profile_window.json, gpu.csv, server.log)")
    for exp in ("p7d-l-fp16tp2-profile-r1", "p7d-l-fp16tp2-profile-r4", "p7e-l-fp16tp2-profile-r1",
                "p7e-l-fp16tp2-profile-r4"):
        for rd in runs(exp):
            pw = load(rd / "profile_window.json") if (rd / "profile_window.json").exists() else {}
            ex = pw.get("export") or {}
            stop = pw.get("stop_ack_unix")
            rows = list(csv.DictReader(open(rd / "gpu.csv"))) if (rd / "gpu.csv").exists() else []
            out = []
            for dev in ("0", "1"):
                ts = [(float(r["t_unix"]), float(r["mem_used_mb"] or 0)) for r in rows if r["device"] == dev]
                gone = next((t - stop for t, m in ts if stop and t > stop and m < 2000), None)
                gaps = [b[0] - a[0] for a, b in zip(ts, ts[1:], strict=False) if stop and a[0] > stop]
                out.append(f"GPU{dev}: {len(ts)} samples, memory < 2 GB at stop+{f(gone, 0)} s, "
                           f"largest sample gap after stop {f(max(gaps) if gaps else None, 0)} s")
            log = (rd / "server.log").read_text(errors="replace") if (rd / "server.log").exists() else ""
            deaths = re.findall(r"(Engine process \(pid \d+\) died"
                                r"|Worker VllmWorkerProcess pid \d+ died, exit code: -?\d+)", log)
            m = load(rd / "meta.json")
            print(f"{exp}/{rd.name}: {m.get('start_utc')} -> {m.get('end_utc')}; export files "
                  f"{len(ex.get('files') or [])} of {ex.get('n_expected', '-')}, wait {f(ex.get('wait_s'), 0)} s, "
                  f"error {pw.get('error')}")
            print(f"  {'; '.join(out)}; server log: {deaths or 'no death line'}")
    env = (RES / "kaggle-logs" / "p7e-env.txt")
    if env.exists():
        m = re.search(r"Mem:\s+(\d+).*\nSwap:\s+(\d+)", env.read_text())
        print(f"p7e host memory (free -g): total {m.group(1) if m else '?'} GB, swap {m.group(2) if m else '?'} GB")


# --- 6. AC3: comm share --------------------------------------------------------------------------------------------

def comm():
    section("6. AC3: comm share from rank 0's traces (hta/comm_share.json, hta/forward_breakdown.csv)")
    exp = "p7e-l-fp16tp2-profile-r1"
    for rd in runs(exp):
        p = rd / "hta" / "comm_share.json"
        if not p.exists():
            print(f"{rd.name}: no trace written")
            continue
        cs = load(p)
        for rank, kinds in cs["per_rank"].items():
            for kind, k in kinds.items():
                print(f"{rd.name} {rank[:24]} {kind}: n {k['n']}, comm {k['comm_us_median'] / 1e3:.2f} ms, span "
                      f"{k['span_us_median'] / 1e3:.1f} ms, share median {k['share_median'] * 100:.1f} %, share of "
                      f"total {k['share_of_total'] * 100:.1f} %, comm kernels/forward "
                      f"{k['all_reduces_per_forward_median']}")
        allf = list(csv.DictReader(open(rd / "hta" / "forward_breakdown.csv")))
        tot = sum(float(r["gpu_span_us"]) for r in allf)
        by_kind = {k: sum(float(r["gpu_span_us"]) for r in allf if r["kind"] == k) / tot for k in ("decode", "mixed",
                                                                                                    "prefill")}
        print(f"  all {len(allf)} forwards: comm {sum(float(r['comm_us']) for r in allf) / tot * 100:.1f} % of total "
              f"forward time; time by kind " + ", ".join(f"{k} {v * 100:.1f} %" for k, v in by_kind.items()))
        rows = [r for r in allf if r["kind"] == "decode"]
        for b in sorted({int(r["decode_rows"]) for r in rows}):
            rr = [r for r in rows if int(r["decode_rows"]) == b]
            def mk(k, rr=rr):
                return med(float(r[k]) for r in rr) / 1e3

            print(f"  decode batch {b}: n {len(rr)}, span {mk('gpu_span_us'):.2f} ms, gemm {mk('gemm_us'):.2f}, attn "
                  f"{mk('attn_us'):.2f}, other {mk('other_us'):.2f}, comm {mk('comm_us'):.2f}, idle {mk('idle_us'):.2f}"
                  f", share {med(float(r['comm_us']) / float(r['gpu_span_us']) for r in rr) * 100:.1f} %")
        kb = load(rd / "hta" / "kernel_busy.json")
        for name, k in kb.items():
            ar = next((x for x in k["top_kernels"] if "cross_device_reduce" in x["name"]), None)
            print(f"  kernel_busy {name[:24]}: busy {k['busy_frac']:.3f}, custom all-reduce "
                  f"{ar['count'] if ar else 0} kernels, {f(ar['total_us'] / 1e3 if ar else None, 1)} ms")
    section("6b. AC3 from the traces: comm by kernel family and custom all-reduce time vs message size")
    traces = sorted(RES.glob(f"{exp}/*/traces/*.pt.trace.json.gz"))
    if not traces:
        print("traces not unpacked (gitignored): unzip p7e-traces.zip at the repo root to reproduce this section")
        return

    def fam(n: str):
        return ("custom all-reduce" if "cross_device_reduce" in n else "NCCL broadcast" if "Broadcast" in n else
                "NCCL SendRecv" if "SendRecv" in n else "NCCL other" if "nccl" in n.lower() else None)

    for p in traces:
        t = ta.load_trace(p)
        fw = ta.vllm_forward_breakdown(t)
        ks = sorted((e for e in t["traceEvents"] if e.get("cat") == "kernel" and "dur" in e), key=lambda e: e["ts"])
        ts = [float(e["ts"]) for e in ks]
        famd: dict[str, list] = {}
        sizes = []
        for r in fw:
            a = bisect.bisect_left(ts, r["t_start_us"])
            b = bisect.bisect_left(ts, r["t_start_us"] + r["gpu_span_us"])
            acc: dict[str, list] = {}
            for e in ks[a:b]:
                k = fam(str(e["name"]))
                if k:
                    acc.setdefault(k, []).append(float(e["dur"]))
            if r["kind"] == "decode":
                for k, v in acc.items():
                    famd.setdefault(k, []).append((sum(v), len(v)))
            if acc.get("custom all-reduce"):
                sizes.append((r["n_tokens"], st.median(acc["custom all-reduce"]), min(acc["custom all-reduce"])))
        print(f"{p.parent.parent.name} (decode forwards, medians per forward):")
        for k, v in famd.items():
            print(f"  {k}: {med(x for x, _ in v) / 1e3:.3f} ms, {med(c for _, c in v)} kernels, "
                  f"{med(x / c for x, c in v):.1f} us per kernel")
        for lo, hi in ((1, 1), (2, 8), (9, 64), (65, 200), (201, 10**6)):
            g = [x for x in sizes if lo <= x[0] <= hi]
            if g:
                n = med(x[0] for x in g)
                byts = n * 4096 * 2  # hidden 4096, FP16
                print(f"  tokens {lo}-{hi}: {len(g)} forwards, median {n:g} tokens = {byts / 2**20:.3f} MiB, kernel "
                      f"median {med(x[1] for x in g):.1f} us (fastest-in-forward {med(x[2] for x in g):.1f} us), "
                      f"algbw {byts / med(x[1] for x in g) / 1e3:.2f} GB/s")


# --- 7. TP=2 low-load TPOT by session ----------------------------------------------------------------------------

def session_effect():
    section("7. TP=2 low-load TPOT / ITL P50 by session (cards)")
    for exp in ("p7b-l-fp16tp2-svc", "p7d-l-fp16tp2-profile-r1", "p7e-l-fp16tp2-profile-r1"):
        rs = runs(exp)
        ss = [summ(rd) for rd in rs]
        print(f"{exp} (cards {cards(rs[0]) if rs else '?'}): TPOT P50 {rng([lat(s, 'tpot_s') for s in ss], 1, 1e3)}"
              f" ms, ITL P50 {rng([lat(s, 'itl_s') for s in ss], 1, 1e3)} ms, measured requests per run "
              f"{rng([s['n_measured'] for s in ss], 0)}, achieved "
              f"{rng([s['achieved_rps'] for s in ss], 2)} req/s")


# --- 8. AC5: speech placement --------------------------------------------------------------------------------------

def speech():
    section("8. AC5: speech placement (sweep.json; per point: P95 TTFT_speech of each run)")
    for exp in ("p7c-speech-split-sweep", "p7d-speech-split-recheck", "p7c-speech-coloc-recheck",
                "p7c-speech-coloc-mps-recheck"):
        p = RES / exp / "sweep.json"
        if not p.exists():
            continue
        sw = load(p)
        rs = runs(exp)
        print(f"{exp} (cards {cards(rs[0]) if rs else '?'}): capacity {f(sw['capacity_users'], 3)} users = "
              f"{sw['capacity_rps']} req/s, bracket {sw['bracket_rps']} req/s")
        for pt in sw["points"]:
            vals = []
            for rid in pt.get("run_ids") or []:
                rd = RES / exp / rid
                if (rd / "summary.json").exists():
                    s = summ(rd)
                    st_ = (s.get("speech") or {}).get("stages_ms") or {}
                    vals.append((s["slo"]["ttft_p95_s"], s["slo"]["meets"], (st_.get("asr_queue_ms") or {}).get("p95"),
                                 (st_.get("asr_compute_ms") or {}).get("p50")))
            print(f"  {pt['rate_rps']} req/s: meets {pt.get('meets')}; per run TTFT_speech P95 / meets / ASR queue P95 "
                  f"ms / ASR compute P50 ms: " + "; ".join(f"{f(a, 3)} {b} {f(c, 0)} {f(d, 0)}" for a, b, c, d in vals))


if __name__ == "__main__":
    print("# P7 multi-GPU evidence (generated by docs/analysis/p7_multigpu.py; do not edit by hand)")
    sessions()
    waterfall()
    alongside()
    guard()
    capacities()
    little()
    allreduce()
    export_failure()
    comm()
    session_effect()
    speech()
