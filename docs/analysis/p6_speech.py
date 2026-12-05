"""P6 speech-layer evidence (batch p6b, card GPU-ad3468ad, code 97e1f31): every number in docs/analysis/P6-speech.md
that is not in P6-recheck-evidence.txt comes from this script's output.

Reads only result files (summary.json, meta.json, requests.jsonl, quality.json, sweep*.json, asrbench.json,
roofs.json, hta/*.csv) and, for section 9, the uncommitted profiler traces (gitignored; unpacked from the student's
p6b-traces.zip into results/p6b-speech-profile/<run>/traces/). Writes nothing but stdout.
Usage: .venv/bin/python docs/analysis/p6_speech.py > docs/analysis/P6-speech-evidence.txt
"""

from __future__ import annotations

import csv
import json
import statistics as st
from collections import Counter
from pathlib import Path

from llmserve.analysis import figures, speech
from llmserve.analysis.metrics import percentile
from llmserve.profiling import trace_analysis as ta

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
P3_REF = "p3-baseline-svc/20261109T184653-9bc91b5"  # SPEC 5.4 reference


def load(p: Path):
    return json.loads(p.read_text())


def runs(exp: str) -> list[Path]:
    return sorted(p for p in (RES / exp).iterdir() if p.is_dir() and (p / "meta.json").exists())


def summ(rd: Path) -> dict:
    return load(rd / "summary.json")


def recs(rd: Path) -> list[dict]:
    return [json.loads(x) for x in (rd / "requests.jsonl").read_text().splitlines() if x.strip()]


def card(rd: Path) -> str:
    h = load(rd / "meta.json").get("hardware") or {}
    return ((h.get("backend_gpu") or {}).get("uuid") or "?")[:12]


def f(x, nd=1, scale=1.0):
    return "-" if x is None else f"{x * scale:.{nd}f}"


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def stage(s: dict, name: str, q: str):
    return ((s.get("speech") or {}).get("stages_ms") or {}).get(name, {}).get(q)


def h(title: str) -> None:
    print()
    print("=" * 110)
    print(title)
    print("=" * 110)


# --- 1. inventory ---------------------------------------------------------------------------------------------------

SERIES = ["p6b-roofs", "p6b-asrbench", "p6b-speech-svc", "p6b-text-svc", "p6b-speech-lowload", "p6b-speech-sweep-none",
          "p6b-speech-sweep-dyn8", "p6b-text-coloc-recheck", "p6b-speech-profile"]


def inventory() -> None:
    h("1. Inventory: run directories, card, code, send-lag validity")
    print(f"  {'series':26} {'runs':>4} {'cards':16} {'code':10} {'dirty':>5} {'send-lag valid':>14} "
          f"{'lag P99 max ms':>14}")
    for exp in SERIES:
        rds = runs(exp)
        metas = [load(rd / "meta.json") for rd in rds]
        cards = sorted({card(rd) for rd in rds})
        codes = sorted({str(m.get("git_commit", "?"))[:7] for m in metas})
        dirty = sum(bool(m.get("git_dirty")) for m in metas)
        sums = [summ(rd) for rd in rds if (rd / "summary.json").exists()]
        valid = sum(s["send_lag_ms"]["valid"] for s in sums)
        lag = max((s["send_lag_ms"]["p99"] for s in sums if s["send_lag_ms"].get("p99") is not None), default=None)
        print(f"  {exp:26} {len(rds):4d} {','.join(cards):16} {','.join(codes):10} {dirty:5d} "
              f"{(str(valid) + '/' + str(len(sums))) if sums else 'n/a':>14} {f(lag, 2):>14}")


# --- 2. quality (P6-AC2) and the SPEC 5.4 guard ----------------------------------------------------------------------

def quality() -> None:
    h("2. Quality (P6-AC2): WER on the 265 test utterances; end-to-end chrF++ (ASR -> LLM) vs text; SPEC 5.4 guard")
    ref = summ(RES / P3_REF)
    print(f"  P3 reference {P3_REF}: n_out mean {ref['output_len']['mean']:.2f}, cap-hit {ref['cap_hit']['rate']:.4f}")
    print(f"  {'series/run':42} {'WER meas':>8} {'chrF++ meas':>11} {'BLEU meas':>9} {'n':>4} {'n_out mean':>10} "
          f"{'d n_out':>8} {'cap-hit':>8}")
    for exp in ("p6b-speech-svc", "p6b-text-svc"):
        for rd in runs(exp):
            q, s = load(rd / "quality.json"), summ(rd)
            m = q["measured"]
            dn = s["output_len"]["mean"] / ref["output_len"]["mean"] - 1
            print(f"  {exp + '/' + rd.name:42} {f(q.get('wer_measured'), 2, 100):>8} {m['chrf_pp']:11.2f} "
                  f"{m['bleu']:9.2f} {m['n']:4d} {s['output_len']['mean']:10.2f} {dn * 100:+7.2f}% "
                  f"{s['cap_hit']['rate']:8.4f}")
    q = load(runs("p6b-speech-svc")[0] / "quality.json")
    print(f"  WER normaliser: {q.get('wer_normalizer')}; versions {q['versions']}")
    # transcripts identical across the 3 speech repeats?
    texts = [{r["sample_id"]: r.get("asr_text") for r in recs(rd) if not r["warmup"]} for rd in runs("p6b-speech-svc")]
    same = sum(len({t[k] for t in texts}) == 1 for k in texts[0])
    print(f"  ASR transcripts identical across the 3 speech-svc runs: {same}/{len(texts[0])} measured samples")


# --- 3. zero-load stages (back to back) ------------------------------------------------------------------------------

STAGES = ["upload_ms", "gateway_other_ms", "asr_queue_ms", "asr_compute_ms", "asr_encoder_ms", "asr_gateway_ms",
          "llm_ttft_ms", "decode_ms", "ttft_speech_ms"]


def stages_table(exp: str, rds: list[Path], title: str) -> None:
    print(f"  {title}")
    print(f"    {'run':24} " + " ".join(f"{s[:-3]:>13}" for s in STAGES))
    for rd in rds:
        s = summ(rd)
        print(f"    {rd.name:24} " + " ".join(f"{f(stage(s, k, 'p50'), 0):>6}/{f(stage(s, k, 'p95'), 0):>6}"
                                          for k in STAGES))


def zero_load() -> None:
    h("3. Per-stage latency, ms, P50/P95 per run (summary.json -> speech.stages_ms; F8)")
    stages_table("p6b-speech-svc", runs("p6b-speech-svc"), "zero load: p6b-speech-svc (back to back, 3 runs)")
    for rd in runs("p6b-speech-svc"):
        s = summ(rd)
        print(f"    {rd.name}: TPOT P50 {f(s['latency']['tpot_s']['p50'], 1, 1e3)} ms, "
              f"P95 {f(s['latency']['tpot_s']['p95'], 1, 1e3)} ms; "
              f"mean SM clock {s['gpu']['sm_clock_mean_mhz']:.0f} MHz")
    sw = load(RES / "p6b-speech-sweep-none" / "sweep.json")
    pts = {p["rate_rps"]: p["run_ids"] for p in sw["points"]}
    for rate, label in ((0.125, "below capacity"), (0.1875, "at capacity"), (0.2188, "first failing point")):
        stages_table("p6b-speech-sweep-none", [RES / "p6b-speech-sweep-none" / r for r in pts[rate]],
                     f"{label}: p6b-speech-sweep-none at {rate} req/s")
    ach = med([summ(rd)["achieved_rps"] for rd in runs("p6b-speech-lowload")])
    stages_table("p6b-speech-lowload", runs("p6b-speech-lowload"),
                 f"overload: p6b-speech-lowload, offered 0.5 req/s, achieved {ach:.3f} req/s (median of 3 runs) = "
                 f"{ach / sw['capacity_rps']:.2f} x capacity")


# --- 4. sweeps -------------------------------------------------------------------------------------------------------

def sweep_table(exp: str, file: str = "sweep.json") -> None:
    sw = load(RES / exp / file)
    print(f"  {exp}/{file}: tier {sw['tier']}, capacity {sw['capacity_rps']} req/s = {sw['capacity_users']} users, "
          f"bracket {sw['bracket_rps']} req/s, note {sw.get('note')!r}, "
          f"recheck {(sw.get('recheck') or {}).get('outcome')}")
    print(f"    {'rate':>6} {'phase':8} {'run_id':24} {'n_meas':>6} {'P95 TTFT':>9} {'P95 TPOT':>9} "
          f"{'TTFT 1st/2nd':>15} {'lagP99':>6} {'clk':>4} {'W':>3} {'T':>3} {'early':>5} verdict")
    for e in sorted(sw["events"], key=lambda e: (e["rate_rps"], e["run_id"])):
        s = summ(RES / exp / e["run_id"])
        dr = s.get("drift") or {}
        a, b = (dr.get("first_half") or {}).get("ttft_p95_s"), (dr.get("second_half") or {}).get("ttft_p95_s")
        g = s.get("gpu") or {}
        print(f"    {e['rate_rps']:6.4g} {e['phase']:8} {e['run_id']:24} {s['n_measured']:6d} "
              f"{f(s['latency']['ttft_s']['p95'], 3):>9} {f(s['latency']['tpot_s']['p95'], 1, 1e3):>9} "
              f"{f(a, 3):>7}/{f(b, 3):<7} {s['send_lag_ms']['p99']:6.2f} {g.get('sm_clock_mean_mhz') or 0:4.0f} "
              f"{g.get('power_mean_w') or 0:3.0f} {g.get('temp_mean_c') or 0:3.0f} "
              f"{'yes' if s.get('early_stopped') else 'no':>5} {'PASS' if e['meets'] else 'FAIL'}")
    print("    (TTFT = TTFT_speech for speech series; clk = mean SM clock MHz, W = mean power, T = mean °C, from "
          "gpu.csv over the measured window)")


def sweeps() -> None:
    h("4. Capacity sweeps (P6-AC4; SPEC 7.3 with the 60 s window rule)")
    sweep_table("p6b-speech-sweep-none")
    sweep_table("p6b-speech-sweep-dyn8")
    sweep_table("p6b-text-coloc-recheck")
    sweep_table("p6b-text-coloc-recheck", "sweep-relaxed.json")
    for exp in ("p6b-speech-sweep-none", "p6b-speech-sweep-dyn8"):
        sw = load(RES / exp / "sweep.json")
        print(f"  {exp}: {len(sw['events'])} runs, sweep wall time {sw['started_utc'][11:19]} -> "
              f"{sw['finished_utc'][11:19]} UTC")
    # speech vs text capacity on the same card
    sp, tx = load(RES / "p6b-speech-sweep-none" / "sweep.json"), load(RES / "p6b-text-coloc-recheck" / "sweep.json")
    print(f"  same card: text {tx['capacity_users']:.1f} users / speech {sp['capacity_users']:.3f} users = "
          f"{tx['capacity_users'] / sp['capacity_users']:.0f}x")


# --- 5. the ASR overlap split (co-location interference) -------------------------------------------------------------

def overlap_rows(exp: str, run_ids: list[str] | None = None) -> list[dict]:
    rows = []
    for rd in runs(exp):
        if run_ids is None or rd.name in run_ids:
            rows += speech.asr_overlap(recs(rd))
    return rows


def overlap() -> None:
    h("5. ASR compute alone vs overlapped by another request's LLM work (analysis/speech.py; client clock)")
    print("  overlapped = any part of the ASR call's interval [t_asr_event - compute, t_asr_event] covered by another "
          "request's [t_asr_event, t_last]")
    print(f"  {'set':52} {'n':>4} {'share ovl':>9} | {'alone: n':>8} {'compute P50/P95':>16} {'enc P50':>7} | "
          f"{'ovl: n':>6} {'compute P50/P95':>16} {'enc P50':>7} {'cov':>5} | {'queue P95':>9}")
    sets = [("p6b-speech-svc (zero load)", "p6b-speech-svc", None)]
    for exp in ("p6b-speech-sweep-none", "p6b-speech-sweep-dyn8"):
        sw = load(RES / exp / "sweep.json")
        for p in sorted(sw["points"], key=lambda p: p["rate_rps"]):
            sets.append((f"{exp} @ {p['rate_rps']:g} ({p['n_runs']} run{'s' if p['n_runs'] > 1 else ''})", exp,
                         p["run_ids"]))
    sets.append(("p6b-speech-lowload @ 0.5 (3 runs)", "p6b-speech-lowload", None))
    all_ovl = {"alone": [], "overlapped": []}
    for label, exp, rids in sets:
        rows = overlap_rows(exp, rids)
        sp = speech.overlap_split(rows)
        a, o = sp["alone"], sp["overlapped"]
        q95 = percentile([r["queue_ms"] for r in rows if r["queue_ms"] is not None], 95)
        print(f"  {label:52} {sp['n']:4d} {f(sp['overlapped_share'], 2):>9} | {a['n']:8d} "
              f"{f(a['compute_ms']['p50'], 0):>7}/{f(a['compute_ms']['p95'], 0):<8} "
              f"{f(a['encoder_ms']['p50'], 0):>7} | "
              f"{o['n']:6d} {f(o['compute_ms']['p50'], 0):>7}/{f(o['compute_ms']['p95'], 0):<8} "
              f"{f(o['encoder_ms']['p50'], 0):>7} {f(o['coverage_mean'], 2):>5} | {f(q95, 1):>9}")
        if exp == "p6b-speech-sweep-none" and rids and float(label.split("@ ")[1].split(" ")[0]) <= 0.25:
            for r in rows:
                all_ovl["overlapped" if r["coverage"] > 0 else "alone"].append(r["compute_ms"])
    a, o = all_ovl["alone"], all_ovl["overlapped"]
    print(f"  pooled p6b-speech-sweep-none at 0.125-0.25 req/s (8 runs): alone n {len(a)} compute P50 "
          f"{f(percentile(a, 50), 0)} P95 {f(percentile(a, 95), 0)} ms; overlapped n {len(o)} P50 "
          f"{f(percentile(o, 50), 0)} P95 {f(percentile(o, 95), 0)} ms; ratio of P50 "
          f"{percentile(o, 50) / percentile(a, 50):.2f}, of P95 {percentile(o, 95) / percentile(a, 95):.2f}")
    # coverage bins: is the slowdown graded by how much of the call overlapped?
    rows = []
    sw = load(RES / "p6b-speech-sweep-none" / "sweep.json")
    for p in sw["points"]:
        if p["rate_rps"] <= 0.25:
            rows += overlap_rows("p6b-speech-sweep-none", p["run_ids"])
    print("  same pooled set, ASR compute by coverage bin:")
    for lo, hi in ((0.0, 0.0), (0.0, 0.5), (0.5, 0.999), (0.999, 1.0)):
        sel = [r["compute_ms"] for r in rows if (r["coverage"] == 0 if hi == 0 else lo < r["coverage"] <= hi)]
        name = "0 (alone)" if hi == 0 else f"({lo:g}, {hi:g}]"
        print(f"    coverage {name:12} n {len(sel):4d}  compute P50 {f(percentile(sel, 50), 0):>5}  "
              f"P95 {f(percentile(sel, 95), 0):>5} ms")


# --- 6. dynamic(8) vs batch 1 at equal offered rates (P6-AC5) --------------------------------------------------------

def dyn8_vs_none() -> None:
    h("6. ASR dynamic(8) vs batch 1 at equal offered rates (P6-AC5); medians over the runs at each rate")
    pts = {}
    for name, exp in (("none", "p6b-speech-sweep-none"), ("dyn8", "p6b-speech-sweep-dyn8")):
        for p in load(RES / exp / "sweep.json")["points"]:
            pts.setdefault(p["rate_rps"], {})[name] = (exp, p)
    print(f"  {'rate':>6} {'cfg':5} {'runs':>4} {'P95 TTFT_sp s':>13} {'ASR queue P95':>13} "
          f"{'ASR compute P50/P95':>19} {'ASR batch mean':>14} {'P95 TPOT ms':>11} {'success':>7}")
    for rate in sorted(pts):
        if len(pts[rate]) < 2:
            continue
        for name in ("none", "dyn8"):
            exp, p = pts[rate][name]
            ss = [summ(RES / exp / r) for r in p["run_ids"]]
            bm = med([(s.get("speech") or {}).get("asr_batch_size_mean") for s in ss])
            print(f"  {rate:6.4g} {name:5} {len(ss):4d} {f(med([s['latency']['ttft_s']['p95'] for s in ss]), 3):>13} "
                  f"{f(med([stage(s, 'asr_queue_ms', 'p95') for s in ss]), 0):>13} "
                  f"{f(med([stage(s, 'asr_compute_ms', 'p50') for s in ss]), 0):>9}/"
                  f"{f(med([stage(s, 'asr_compute_ms', 'p95') for s in ss]), 0):<9} {f(bm, 2):>14} "
                  f"{f(med([s['latency']['tpot_s']['p95'] for s in ss]), 1, 1e3):>11} "
                  f"{f(med([s['success_rate'] for s in ss]), 3):>7}")


# --- 7. asrbench (alone on the GPU) ----------------------------------------------------------------------------------

def asrbench() -> None:
    h("7. asrbench (p6b-asrbench, Whisper large-v3-turbo FP16 alone on the GPU): medians over 3 repeats")
    (rd,) = runs("p6b-asrbench")
    a = load(rd / "asrbench.json")
    print(f"  run {a['exp_id']}/{a['run_id']}; window_frames {a['load']['window_frames']}; weights "
          f"{a['load']['weights_bytes'] / 1e9:.2f} GB; attn {a['load']['attn_implementation']}")
    for g, secs in a["group_audio_seconds"].items():
        print(f"  group {g}: {len(secs)} utterances, audio {min(secs):.2f}-{max(secs):.2f} s, "
              f"mean {st.mean(secs):.2f} s")
    print(f"  {'group':6} {'B':>3} {'compute ms':>10} {'features':>8} {'encoder':>8} {'enc/utt':>8} {'decoder':>8} "
          f"{'dec/utt':>8} {'utt/s':>6} {'gen tok':>7} {'input shape':>14}")
    for g, rows in a["groups"].items():
        for r in rows:
            if r.get("oom"):
                print(f"  {g:6} {r['batch_size']:3d}  OOM")
                continue
            b = r["batch_size"]
            shape = r["repeats"][0].get("input_shape")
            print(f"  {g:6} {b:3d} {r['compute_ms']['median']:10.1f} {r['features_ms']['median']:8.1f} "
                  f"{r['encoder_ms']['median']:8.1f} {r['encoder_ms_per_utt']['median']:8.1f} "
                  f"{r['decoder_ms']['median']:8.1f} {r['decoder_ms']['median'] / b:8.1f} "
                  f"{r['utt_per_s']['median']:6.2f} {str(r.get('generated_tokens')):>7} {str(shape):>14}")
    g = a.get("gpu") or {}
    keys = ("sm_clock_mean_mhz", "power_mean_w", "temp_mean_c", "gpu_util_mean_pct")
    print(f"  telemetry: {json.dumps({k: g.get(k) for k in keys})}")


# --- 8. the 30 s window in every request (H7 part 2) -----------------------------------------------------------------

def window_check() -> None:
    h("8. H7 part 2: the encoder input of every speech request (asr_timing.input_shape); encoder time vs audio length")
    shapes, n = Counter(), 0
    for exp in ("p6b-speech-svc", "p6b-speech-lowload", "p6b-speech-sweep-none", "p6b-speech-sweep-dyn8",
                "p6b-speech-profile"):
        for rd in runs(exp):
            for r in recs(rd):
                t = r.get("asr_timing")
                if t and t.get("input_shape"):
                    shapes[tuple(t["input_shape"][1:])] += 1
                    n += 1
    print(f"  {n} requests with ASR timing in all p6b speech runs; (mel bins, frames) per request: {dict(shapes)}")
    # zero load: encoder ms vs audio seconds (alone on the GPU in turn, back to back)
    xs, ys = [], []
    for rd in runs("p6b-speech-svc"):
        for r in recs(rd):
            if not r["warmup"] and r.get("asr_timing") and r.get("audio_seconds"):
                xs.append(r["audio_seconds"])
                ys.append(r["asr_timing"]["encoder_ms"])
    mx, my = st.mean(xs), st.mean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sum((x - mx) ** 2 for x in xs)
    short = [y for x, y in zip(xs, ys, strict=True) if x <= 6]
    long_ = [y for x, y in zip(xs, ys, strict=True) if x >= 15]
    print(f"  p6b-speech-svc (3 runs, measured, n {len(xs)}): encoder ms vs audio s: least-squares slope "
          f"{slope:.2f} ms per audio second, mean {my:.1f} ms; audio <= 6 s: n {len(short)} P50 "
          f"{f(percentile(short, 50), 1)} ms; >= 15 s: n {len(long_)} P50 {f(percentile(long_, 50), 1)} ms")
    print("  (the zero-load speech-svc encoder times include the T4's clock state between requests: compare with "
          "asrbench, section 7, which runs back to back)")


# --- 9. H7 part 1: GPU time per process from the profiler traces -----------------------------------------------------

def gpu_time() -> None:
    h("9. H7 part 1: GPU busy time per process (vLLM, ASR) from the p6b-speech-profile traces (3 req/s, saturated)")
    try:
        import hta
        import pandas

        print(f"  HTA {getattr(hta, '__version__', '?')}, pandas {pandas.__version__}: HTA's TraceAnalysis fails "
              "on these traces (hta/summary.json): it writes row indices into an 'index_correlation' column it "
              "created as int16, and pandas refuses the upcast once a trace has > 32 767 events. So the breakdown "
              "below is computed from the trace JSON (trace_analysis.two_process_busy).")
    except ImportError:
        print("  HTA not installed here; see hta/summary.json for the error recorded on Kaggle")
    for rd in runs("p6b-speech-profile"):
        s = summ(rd)
        print(f"  run {rd.name}: achieved {s['achieved_rps']:.3f} req/s, P95 TTFT_speech "
              f"{f(s['latency']['ttft_s']['p95'], 1)} s, mean SM clock {s['gpu']['sm_clock_mean_mhz']:.0f} MHz, "
              f"GPU util {s['gpu']['gpu_util_mean_pct']:.1f} %")
        vt = ta.trace_files(rd / "traces")
        at = ta.trace_files(rd / "traces" / "asr")
        if not vt or not at:
            print("    traces not present locally (gitignored; from the student's p6b-traces.zip)")
            continue
        tv, tasr = ta.load_trace(vt[0]), ta.load_trace(at[0])
        same_clock = tv.get("baseTimeNanoseconds") == tasr.get("baseTimeNanoseconds")
        r = ta.two_process_busy(tv, tasr)
        a, b, c = r["a"], r["b"], r["common"]
        print(f"    same clock base: {same_clock}; vLLM window {a['window_us'] / 1e3:.0f} ms, busy "
              f"{a['busy_us'] / 1e3:.0f} ms = {a['busy_frac'] * 100:.1f} %; ASR window {b['window_us'] / 1e3:.0f} ms, "
              f"busy {b['busy_us'] / 1e3:.0f} ms = {b['busy_frac'] * 100:.1f} %; sum of fractions "
              f"{(a['busy_frac'] + b['busy_frac']) * 100:.0f} %")
        share = a["busy_us"] / (a["busy_us"] + b["busy_us"])
        print(f"    LLM share of the two recorded busy times, vLLM / (vLLM + ASR): {share * 100:.1f} % (the measure "
              "the p6b prediction named; each busy time is an upper bound, see the common window)")
        order = "ASR window first" if b["window_start_us"] < a["window_start_us"] else "vLLM window first"
        if c is None:
            print(f"    windows do not overlap ({order}; gap {r['gap_us'] / 1e3:.1f} ms)")
        else:
            print(f"    common window {c['window_us'] / 1e3:.1f} ms ({order}): vLLM busy {c['a_busy_us'] / 1e3:.1f}, "
                  f"ASR busy {c['b_busy_us'] / 1e3:.1f}, both at once {c['both_us'] / 1e3:.1f}, vLLM only "
                  f"{c['a_only_us'] / 1e3:.1f}, ASR only {c['b_only_us'] / 1e3:.1f}, idle {c['idle_us'] / 1e3:.1f} ms; "
                  f"ASR busy recorded while vLLM also busy: "
                  f"{(c['both_us'] / c['b_busy_us'] * 100) if c['b_busy_us'] else 0:.0f} %")
        for name, tr in (("vLLM", tv), ("ASR", tasr)):
            kb = ta.kernel_busy(tr, top=4)
            tops = "; ".join(f"{k['name'][:48]} {k['share_of_busy'] * 100:.1f} %" for k in kb["top_kernels"])
            print(f"    {name} top kernels (share of its busy time): {tops}")
        fb = rd / "hta" / "forward_breakdown.csv"
        if fb.exists():
            rows = list(csv.DictReader(fb.open()))
            kinds = Counter((r["kind"], int(r["decode_rows"])) for r in rows)
            gemm = [float(r["gemm_us"]) / 1e3 for r in rows if r["kind"] == "decode"]
            span = [float(r["gpu_span_us"]) / 1e3 for r in rows if r["kind"] == "decode"]
            print(f"    vLLM forwards in its window: {len(rows)}; (kind, decode rows): {dict(sorted(kinds.items()))}; "
                  f"decode forward span P50 {f(percentile(span, 50), 1)} ms, "
                  f"GEMM time P50 {f(percentile(gemm, 50), 1)} ms")


def per_request_gpu_time() -> None:
    h("10. H7 part 1, second view: per-request time on the GPU at zero load (p6b-speech-svc, back to back: one process "
      "at a time)")
    print("  ASR = asr_timing.compute_ms (features + encoder + decoder call); LLM = t_last - t_asr_event (prefill + "
          "decode on vLLM, client clock)")
    tot_a = tot_l = 0.0
    for rd in runs("p6b-speech-svc"):
        rs = [r for r in recs(rd) if not r["warmup"] and r["status"] == "ok"]
        asr = [r["asr_timing"]["compute_ms"] / 1e3 for r in rs]
        llm = [(r["t_last_ns"] - r["t_asr_event_ns"]) / 1e9 for r in rs]
        tot_a += sum(asr)
        tot_l += sum(llm)
        print(f"  {rd.name}: n {len(rs)}; ASR P50 {percentile(asr, 50):.3f} s, LLM P50 {percentile(llm, 50):.3f} s; "
              f"LLM share of the summed time {sum(llm) / (sum(llm) + sum(asr)) * 100:.1f} %")
    print(f"  all 3 runs: LLM share {tot_l / (tot_l + tot_a) * 100:.1f} % of the time one or the other process held "
          "the GPU (wall time, launch gaps included)")
    # load at the capacity point: how many LLM streams were active on average?
    sw = load(RES / "p6b-speech-sweep-none" / "sweep.json")
    pt = next(p for p in sw["points"] if p["rate_rps"] == sw["capacity_rps"])
    for rid in pt["run_ids"]:
        rs = [r for r in recs(RES / "p6b-speech-sweep-none" / rid) if r["status"] == "ok"]
        t0 = min(r["t_send_ns"] for r in rs)
        t1 = max(r["t_last_ns"] for r in rs)
        llm = sum(r["t_last_ns"] - r["t_asr_event_ns"] for r in rs)
        asr = sum(r["asr_timing"]["compute_ms"] * 1e6 for r in rs)
        print(f"  at capacity {rid}: mean active LLM streams {llm / (t1 - t0):.2f}, mean active ASR calls "
              f"{asr / (t1 - t0):.2f} (time-weighted over the run)")


# --- 11. card -------------------------------------------------------------------------------------------------------

def card_info() -> None:
    h("11. The card (GPU-ad3468ad): roofs at both ends of the batch, and telemetry at the key points")
    for rd in runs("p6b-roofs"):
        r = load(rd / "roofs.json")
        mm = {k: v["tflops"]["median"] for k, v in r["matmul"].items()}
        print(f"  roofs {rd.name}: copy {r['memory']['copy']['gbps']['median']:.1f} GB/s, read "
              f"{r['memory']['read']['gbps']['median']:.1f} GB/s, matmul TFLOP/s "
              + ", ".join(f"{k}: {v:.1f}" for k, v in mm.items()))
    for exp in ("p6b-text-svc", "p6b-speech-svc", "p6b-speech-lowload"):
        for rd in runs(exp):
            g = summ(rd)["gpu"]
            print(f"  {exp}/{rd.name}: util {g['gpu_util_mean_pct']:.0f} %, "
                  f"SM clock {g['sm_clock_mean_mhz']:.0f} MHz, power {g['power_mean_w']:.1f} W, "
                  f"temp {g['temp_mean_c']:.1f} °C, throttle {g.get('throttle_share')}")
    s = summ(runs("p6b-text-svc")[0])
    print(f"  text svc TPOT P50 {f(s['latency']['tpot_s']['p50'], 1, 1e3)} ms (batch 1, gmu 0.70, chunked, prefix on)")
    for rd in runs("p6b-text-svc")[:1]:
        log = (rd / "server.log").read_text(errors="replace")
        line = next((x for x in log.splitlines() if "# cuda blocks" in x or "# GPU blocks" in x), None)
        print(f"  KV cache at gmu 0.70 (vLLM log, {rd.name}): {line.split('] ')[-1] if line else 'not found'}")


# --- 12. card dependence of the best configuration (ADR-014 illustration) -------------------------------------------

BEST = [("P5 session 2 (v1.5 protocol)", "p5b-fp16pc-chk-sweep-strict", "sweep.json"),
        ("p6a (60 s windows)", "p6a-fp16pc-chk-recheck", "sweep.json"),
        ("p6b (60 s windows, gmu 0.70)", "p6b-text-coloc-recheck", "sweep.json")]


def card_dependence() -> None:
    h("12. ILLUSTRATION (ADR-014, not a model): best LLM-S configuration's strict capacity vs the card's clock")
    print("  clock = median over the capacity-point runs of the telemetry's mean SM clock over the measured window "
          "(figures.sweep_busy_clock), the same value F3/F5 print")
    print(f"  {'session':30} {'series':30} {'card':13} {'users':>6} {'MHz':>5} {'users/MHz':>9} {'W':>5} {'°C':>5}")
    for name, exp, file in BEST:
        sw = load(RES / exp / file)
        pt = next(p for p in sw["points"] if p["rate_rps"] == sw["capacity_rps"])
        clk = figures.sweep_busy_clock(RES, exp, file)
        gs = [summ(RES / exp / r)["gpu"] for r in pt["run_ids"]]
        print(f"  {name:30} {exp:30} {card(RES / exp / pt['run_ids'][0]):13} {sw['capacity_users']:6.1f} "
              f"{clk:5.0f} {sw['capacity_users'] / clk:9.3f} {med([g.get('power_mean_w') for g in gs]):5.1f} "
              f"{med([g.get('temp_mean_c') for g in gs]):5.1f}")


def main() -> None:
    print("P6 speech-layer evidence (docs/analysis/p6_speech.py). Card GPU-ad3468ad (device 0 of 2 T4s), code 97e1f31,")
    print("batch p6b 2026-11-12 05:44-13:51 UTC. Medians and percentiles as defined in each section.")
    inventory()
    quality()
    zero_load()
    sweeps()
    overlap()
    dyn8_vs_none()
    asrbench()
    window_check()
    gpu_time()
    per_request_gpu_time()
    card_info()
    card_dependence()


if __name__ == "__main__":
    main()
