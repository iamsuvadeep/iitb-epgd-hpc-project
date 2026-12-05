# ruff: noqa: E501
"""Derived numbers for docs/analysis/P4-batching.md, recomputed from committed run directories only.

Run from the repo root:  .venv/bin/python docs/analysis/p4_evidence.py > docs/analysis/P4-batching-evidence.txt
Nothing here is measured anew; every value is a function of files under results/ (run IDs printed next to it), plus
the local FLEURS manifest (data/manifests, not committed: references for the chrF++ comparison) and the batching
simulator's pre-batch-B step model (docs/notes/P4-batchsim-pre-batchB.json). Roofline values and simulator values
are PREDICTIONS and are labelled so.
"""

from __future__ import annotations

import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from llmserve.analysis import aggregate, batchsim, figures, metrics, replay, roofline
from llmserve.backends.hf_batched import make_policy
from llmserve.eval import quality
from llmserve.workload import traces

R = Path("results")
W_BYTES, N_PARAMS, KV = 6_425_499_648, 3_212_749_824, 114_688  # P3 load info; KV from the model config (note 5.1)


def runs(exp):
    return aggregate.run_dirs(R / exp)


def recs(rd, measured=True):
    return [r for r in aggregate.load_requests(rd) if r.get("status") == "ok" and not (measured and r.get("warmup"))]


def summ(rd):
    return json.loads((Path(rd) / "summary.json").read_text())


def meta(rd):
    return json.loads((Path(rd) / "meta.json").read_text())


def card(rd):
    return figures.run_card(R, Path(rd))


def busy_clock(rd):
    rows = [x for x in csv.DictReader(open(Path(rd) / "gpu.csv")) if x["source"] == "nvml" and x["device"] == "0"
            and float(x["gpu_util_pct"] or 0) > 50]
    return st.median(float(x["sm_clock_mhz"]) for x in rows) if rows else None, \
        st.median(float(x["power_w"]) for x in rows) if rows else None


def section(t):
    print(f"\n## {t}")


# ---------------------------------------------------------------- cards and roofs
section("Cards and roofs (SPEC 7.2: every comparison names its card)")
for rd in runs("p4-roofs"):
    j = json.loads((rd / "roofs.json").read_text())
    rf = roofline.Roofs.from_json(j, card(rd))
    print(f"p4-roofs/{rd.name}: card {card(rd)}; copy {rf.bw_gbps:.1f} GB/s, sustained FP16 {rf.tflops_sustained:.1f} TFLOP/s, burst {rf.tflops_burst:.1f}")
for e in ("p4-batchbench", "p4-baseline-validation-relaxed", "p4-o1-bringup", "p4-o1-dyn16-sweep", "p4-o1-dyn16-censored",
          "p4-o1-dyn16-profile", "p4-o1-static16-sweep", "p4-o1-static16-censored"):
    cs = sorted({card(rd) for rd in runs(e)})
    print(f"{e}: {len(runs(e))} runs on {cs}")
print("P3 baseline inputs (service times p3-baseline-svc, calibration p3-baseline-lowload) ran on card A of P3; "
      "see results/kaggle-logs/p3a-env.txt and the P3 note")

# ---------------------------------------------------------------- batchbench, H1, H2
section("Batch-size lever (AC2, H1, H2): results/p4-batchbench")
bbd = runs("p4-batchbench")[0]
bb = json.loads((bbd / "batchbench.json").read_text())
f1 = figures.f1_table(R, bbd)
print(f"run {bbd.name}, roofs {f1['roofs_match']}")
print("B | step ms (median, min-max) | roofline ms (pred.) | ratio | decode tok/s | useful tok/s | waste | peak MB")
for r in f1["rows"]:
    s = r["step_full_ms"]
    print(f"{r['batch_size']:3d} | {s['median']:6.1f} ({s['min']:.1f}-{s['max']:.1f}) | {r['pred_roof_ms']:5.1f} | "
          f"{s['median'] / r['pred_roof_ms']:4.2f} | {r['decode_tok_s']['median']:6.1f} | {r['useful_tok_s']['median']:5.1f} | "
          f"{r['waste_frac']:.2f} | {r['peak_mem_mb']['median']:.0f}")
rows = {r["batch_size"]: r for r in f1["rows"]}
w_ms = W_BYTES / (f1["roofs"]["bw_gbps"] * 1e9) * 1e3
print(f"H1: B=1 step {rows[1]['step_full_ms']['median']:.2f} ms / weight read {w_ms:.2f} ms = "
      f"{rows[1]['step_full_ms']['median'] / w_ms:.3f}x (limit 1.5x)")
g = rows[32]["decode_tok_s"]["median"] / rows[1]["decode_tok_s"]["median"]
print(f"H2: decode tok/s B=32 / B=1 = {rows[32]['decode_tok_s']['median']:.1f} / {rows[1]['decode_tok_s']['median']:.1f} = "
      f"{g:.2f}x (needs >= 10x); step B=32 / B=1 = {rows[32]['step_full_ms']['median'] / rows[1]['step_full_ms']['median']:.2f}x "
      f"(sub-linear: < 32x); OOM at {bb.get('oom_at')}")
print(f"output lengths identical across repeats at every B (batchbench compares lengths only, not token ids): "
      f"{all(p.get('outputs_identical_across_repeats') for p in bb['points'])}")
fit_bb = batchsim.StepModel.fit(bb)
print(f"relative LSQ fit (batchbench only): step = {fit_bb.s0 * 1e3:.2f} + {fit_bb.s_seq * 1e3:.3f}*B + "
      f"{fit_bb.s_ctx * 1e6:.3f}e-3*B*ctx ms; per (seq x ctx token) {fit_bb.s_ctx * 1e6:.2f} us vs KV read "
      f"{KV / (f1['roofs']['bw_gbps'] * 1e9) * 1e6:.3f} us = {fit_bb.s_ctx / (KV / (f1['roofs']['bw_gbps'] * 1e9)):.1f}x")

# ---------------------------------------------------------------- baseline relaxed (b)
section("Baseline relaxed tier: replay + (b) validation run (AC3, SPEC 7.5)")
rp = json.loads((R / "p4-baseline-replay" / "replay.json").read_text())
for tier in ("strict", "relaxed"):
    t = rp["tiers"][tier]
    e2e = t["end_to_end"]["b"]
    print(f"[{tier}] capacity {t['capacity']['capacity_rps']:.5f} req/s = {t['capacity']['capacity_users']:.3f} users; "
          f"uncal {t['capacity_uncalibrated']['capacity_users']:.3f}, (b)-factors {t['capacity_b_factors']['capacity_users']:.3f}, "
          f"range {t['capacity']['range_rel'] * 100:.1f} %; (b) {e2e['exp_id']} {e2e['run_ids']}: predicted "
          f"{e2e['predicted_ttft_p95_s']:.3f} s vs measured {e2e['measured_ttft_p95_s']:.3f} s ({e2e['rel_error'] * 100:+.1f} %) -> "
          f"{t['outcome']}: '{t['label']}'")
print(f"replay.json git {rp['git_commit']} dirty {rp['git_dirty']}")
brd = runs("p4-baseline-validation-relaxed")[0]
table = {p["sample_id"]: p for p in rp["inputs"]["per_sample"]}
rr = sorted(recs(brd, measured=False), key=lambda r: r["t_send_ns"])
prev, ratio_s, ratio_tp, tp_real = 0, [], [], []
for r in rr:
    start = max(r["t_send_ns"], prev)
    prev = r["t_last_ns"]
    p = table[r["sample_id"]]
    ratio_s.append((r["t_last_ns"] - start) / 1e9 / p["S"])
    t = metrics.tpot_s(r)
    if t is not None and p["TPOT"]:
        ratio_tp.append(t / p["TPOT"])
        if not r["warmup"]:
            tp_real.append(t)
print(f"(b) {brd.name} card {card(brd)}: median S_real/S {st.median(ratio_s):.3f} (P10 {metrics.percentile(ratio_s, 10):.3f}, "
      f"P90 {metrics.percentile(ratio_s, 90):.3f}); median TPOT_real/TPOT {st.median(ratio_tp):.3f}")
tp3 = [table[r["sample_id"]]["TPOT"] for r in rr if not r["warmup"] and table[r["sample_id"]]["TPOT"]]
print(f"measured TPOT P50/P95/max {metrics.percentile(tp_real, 50) * 1e3:.1f}/{metrics.percentile(tp_real, 95) * 1e3:.1f}/"
      f"{max(tp_real) * 1e3:.1f} ms vs P3 inputs on the same samples {metrics.percentile(tp3, 50) * 1e3:.1f}/"
      f"{metrics.percentile(tp3, 95) * 1e3:.1f}/{max(tp3) * 1e3:.1f} ms")
svc = runs("p3-baseline-svc")
nout3 = {r["sample_id"]: r["n_out"] for r in recs(svc[0])}
print(f"output lengths identical to P3 for {sum(r['n_out'] == nout3.get(r['sample_id']) for r in rr)}/{len(rr)} requests")
print(f"busy SM clock MHz / power W: (b) {busy_clock(brd)}; P3 service-time runs (card A) {[(d.name, busy_clock(d)) for d in svc]}")
for d in aggregate.run_dirs(R / "p3-roofs"):
    rf = roofline.Roofs.from_json(json.loads((d / "roofs.json").read_text()), None)
    print(f"P3 roofs p3-roofs/{d.name} (card {card(d)}): copy {rf.bw_gbps:.1f} GB/s, sustained FP16 {rf.tflops_sustained:.1f} TFLOP/s")
print(f"P3 service-time runs' card: {sorted({card(d) for d in svc})}")
t0 = rr[0]["t_send_ns"]
rows_b = [{"t_offset_s": (r["t_send_ns"] - t0) / 1e9, "sample_id": r["sample_id"]} for r in rr]
for k in (1.0, 1.03, 1.065, 1.10):
    t2 = {s: dict(p, S=p["S"] * k, F=p["F"] * k) for s, p in table.items()}
    q = replay.replay_rows(rows_b, t2, slo=metrics.TEXT_RELAXED_SLO)
    print(f"  sensitivity: every S, F x {k:.3f} -> replayed P95 TTFT {q['ttft_p95_s']:.2f} s (uncalibrated)")

# sensitivity (not a SPEC 7.5 capacity): the baseline's relaxed capacity if every service time ran at the (b)
# card's measured median slowdown, i.e. on a card like the one O1 was compared on
from llmserve.workload import fleurs  # noqa: E402

mfile = fleurs.manifest_path(Path("."), "test")
mrows, msha = fleurs.load_manifest(mfile), fleurs.sha256_file(mfile)
mrows = [m for m in mrows if m["sample_id"] in table]
cal = rp["calibration"]
for k in (1.0, st.median(ratio_s)):
    t2 = {s_: dict(p, S=p["S"] * k, F=p["F"] * k) for s_, p in table.items()}
    c = replay.search_capacity(t2, mrows, msha, n=rp["config"]["search"]["n_requests"], seed=rp["config"]["search"]["seed"],
                               slo=metrics.TEXT_RELAXED_SLO, start_rps=0.01, cal={"k_S": cal["k_S"], "d_F_s": cal["d_F_s"]})
    print(f"  sensitivity: relaxed replay capacity with every S, F x {k:.3f} (calibrated) = {c['capacity_rps']:.4f} req/s = "
          f"{10 * c['capacity_rps']:.2f} users")

# ---------------------------------------------------------------- simulator: bring-up, then the sweeps out of sample
section("Batching simulator: predictions vs measurements (predictions labelled)")
pre_a = batchsim.StepModel(**json.loads(Path("docs/notes/P4-batchsim-pre-batchA.json").read_text())["model"])
pre_b = batchsim.StepModel(**json.loads(Path("docs/notes/P4-batchsim-pre-batchB.json").read_text())["model"])
lengths = batchsim.lengths_from_svc(R / "p3-baseline-svc")


def predict(rd, model):
    rr_ = sorted(recs(rd, measured=False), key=lambda r: r["t_send_ns"])
    hdr, rows_ = traces.load_trace(R / "traces" / f"{meta(rd)['trace_id']}.jsonl")
    pol = make_policy(batchsim.parse_policy(
        "static:{batch_size}:{timeout_ms}".format(**meta(rd)["config"]["backend"]["policy"])
        if meta(rd)["config"]["backend"]["policy"]["kind"] == "static"
        else "dynamic:{max_batch}:{max_wait_ms}".format(**meta(rd)["config"]["backend"]["policy"])))
    sim = batchsim.simulate([r["t_offset_s"] for r in rows_], [lengths[r["sample_id"]][0] for r in rows_],
                            [lengths[r["sample_id"]][1] for r in rows_], pol, model)
    j = batchsim.judge(sim, metrics.TEXT_SLO, metrics.warmup_count(len(rows_)))
    return j, len(rr_)


for rd in runs("p4-o1-bringup"):
    ja, _ = predict(rd, pre_a)
    s = summ(rd)
    print(f"bring-up {rd.name}: measured P95 TTFT {s['latency']['ttft_s']['p95']:.2f} s, P50 {s['latency']['ttft_s']['p50']:.2f} s; "
          f"pre-batch-A prediction (on the trace) P95 {ja['ttft_p95_s']:.2f} s, P50 {ja['ttft_p50_s']:.2f} s")
print(f"pre-batch-B model: {pre_b.source}")
for e in ("p4-o1-dyn16-sweep", "p4-o1-static16-sweep", "p4-o1-dyn16-censored", "p4-o1-static16-censored"):
    by = defaultdict(list)
    for rd in runs(e):
        by[meta(rd)["trace_id"]].append(rd)
    for tid, rds in sorted(by.items(), key=lambda kv: meta(kv[1][0])["offered_rps"]):
        jb, _ = predict(rds[0], pre_b)
        m = [summ(rd)["latency"]["ttft_s"]["p95"] for rd in rds]
        print(f"{e} {tid}: measured P95 TTFT {[round(x, 2) for x in m]} (median {st.median(m):.2f}) vs predicted "
              f"{jb['ttft_p95_s']:.2f} s ({(jb['ttft_p95_s'] / st.median(m) - 1) * 100:+.0f} %)")

# ---------------------------------------------------------------- sweeps and censored tests
section("Capacity sweeps (relaxed tier) and censored strict tests (AC3)")
for e in ("p4-o1-dyn16-sweep", "p4-o1-static16-sweep"):
    sw = json.loads((R / e / "sweep.json").read_text())
    print(f"{e}: capacity {sw['capacity_rps']} req/s = {sw['capacity_users']} users, bracket {sw['bracket_rps']} req/s; "
          f"{len(sw['events'])} runs")
    by = defaultdict(list)
    for rd in runs(e):
        by[meta(rd)["offered_rps"]].append(rd)
    stable = []
    for rate, rds in sorted(by.items()):
        ss = [summ(rd) for rd in rds]
        ok = all(not s["early_stopped"] and s["success_rate"] >= 0.99 for s in ss)
        if ok:
            stable.append(rate)
        print(f"  {rate:g} req/s: {len(rds)} run(s) {[rd.name for rd in rds]}; P95 TTFT {[round(s['latency']['ttft_s']['p95'], 2) for s in ss]}; "
              f"P95 TPOT {[round(s['latency']['tpot_s']['p95'] * 1e3, 1) for s in ss]} ms; relaxed {[s['slo_relaxed']['meets'] for s in ss]}; "
              f"success {[s['success_rate'] for s in ss]}; early-stopped {[s['early_stopped'] for s in ss]}; "
              f"out tok/s {[round(s['output_tokens_per_s'], 1) for s in ss]}; send-lag P99 max {max(s['send_lag_ms']['p99'] for s in ss):.2f} ms")
    print(f"  highest offered rate that stayed stable (no early stop, success >= 99 %): {max(stable)} req/s")
for e in ("p4-o1-dyn16-censored", "p4-o1-static16-censored"):
    c = json.loads((R / e / "sweep.json").read_text())
    vals = [round(summ(rd)["latency"]["ttft_s"]["p95"], 3) for rd in runs(e)]
    print(f"{e}: P95 TTFT per run {vals} (runs {[rd.name for rd in runs(e)]}); median {c['median_ttft_p95_s']:.3f} s -> '{c['label']}'")

# ---------------------------------------------------------------- comparison table
section("Comparison: best setting vs baseline (AC3)")
# SPEC 5.4 output-length reference (client n_out, P3 service-time run); the server's n_new also counts EOS
mean_nout = summ(svc[0])["output_len"]["mean"]
cap_b = {t: rp["tiers"][t]["capacity"]["capacity_rps"] for t in ("strict", "relaxed")}
print(f"baseline hf_sequential: strict {cap_b['strict'] * 10:.3f} users (replay, validated); relaxed {cap_b['relaxed'] * 10:.2f} users "
      f"(replay, end-to-end check failed); output tok/s at relaxed capacity = lambda x mean n_out = {cap_b['relaxed']:.4f} x "
      f"{mean_nout:.2f} (P3 reference {svc[0].name}) = {cap_b['relaxed'] * mean_nout:.2f} (derived, replay); saturation 1/E[S] = {1 / rp['inputs']['S_mean_s']:.3f} req/s")
for e in ("p4-o1-dyn16-sweep", "p4-o1-static16-sweep"):
    sw = json.loads((R / e / "sweep.json").read_text())
    at = [summ(rd) for rd in runs(e) if meta(rd)["offered_rps"] == sw["capacity_rps"]]
    print(f"{e}: relaxed {sw['capacity_users']} users = {sw['capacity_users'] / (cap_b['relaxed'] * 10):.2f}x baseline; "
          f"measured output tok/s at capacity {[round(s['output_tokens_per_s'], 1) for s in at]} "
          f"(median {st.median(s['output_tokens_per_s'] for s in at):.1f}) = "
          f"{st.median(s['output_tokens_per_s'] for s in at) / (cap_b['relaxed'] * mean_nout):.2f}x baseline; at capacity "
          f"n_out mean {st.mean(s['output_len']['mean'] for s in at):.2f} (P3 reference {mean_nout:.2f}, SPEC 5.4 +-10 %), "
          f"cap-hit {max(s['cap_hit']['rate'] for s in at)} (reference {summ(svc[0])['cap_hit']['rate']}, +2 points)")
print(f"baseline output-length reference {svc[0].name}: n_out mean {mean_nout:.2f}, cap-hit {summ(svc[0])['cap_hit']['rate']}")

# ---------------------------------------------------------------- AC4 waste and head-of-line
section("Waste and head-of-line blocking (AC4), from the server's batch log")
for e in ("p4-o1-dyn16-sweep", "p4-o1-static16-sweep", "p4-o1-dyn16-censored", "p4-o1-static16-censored"):
    by = defaultdict(list)
    for rd in runs(e):
        by[meta(rd)["offered_rps"]].append(rd)
    for rate, rds in sorted(by.items()):
        bs = [b for rd in rds for b in figures.server_batches(rd)]
        comp = sum(b["computed_decode_tokens"] for b in bs) + sum(b["computed_prefill_tokens"] for b in bs)
        pad = sum(b["padding_tokens"] for b in bs)
        idle = sum(b["idle_slot_tokens"] for b in bs)
        sizes = [b["batch_size"] for b in bs]
        busy = sum((b["t_end_ns"] - b["t_start_ns"]) for b in bs) / 1e9
        wall = sum((max(b["t_end_ns"] for b in figures.server_batches(rd)) - min(b["t_start_ns"] for b in figures.server_batches(rd))) / 1e9 for rd in rds)
        hol = [figures.hol_table(rd) for rd in rds]
        nb, ni = sum(h["n_busy"] for h in hol), sum(h["n_idle"] for h in hol)
        p95b = st.median([h["ttft_p95_busy_s"] for h in hol if h["ttft_p95_busy_s"] is not None] or [float("nan")])
        p50i = st.median([h["ttft_p50_idle_s"] for h in hol if h["ttft_p50_idle_s"] is not None] or [float("nan")])
        blk = st.median([h["blocked_p50_s"] for h in hol if h["blocked_p50_s"] is not None] or [float("nan")])
        print(f"{e} {rate:g} req/s ({len(rds)} runs): batches {len(bs)}, mean B {st.mean(sizes):.2f}, max {max(sizes)}; "
              f"waste (padding + idle slots) {(pad + idle) / comp * 100:.1f} % of computed tokens (padding {pad / comp * 100:.1f} %, "
              f"idle slots {idle / comp * 100:.1f} %); GPU busy {busy / wall * 100:.0f} % of the serving span; "
              f"arrivals at a busy GPU {nb}/{nb + ni} ({nb / (nb + ni) * 100:.0f} %): TTFT P95 busy {p95b:.2f} s vs P50 idle {p50i:.2f} s, "
              f"median wait for the running batch {blk:.2f} s")

# ---------------------------------------------------------------- AC5 quality
section("Quality vs P3 reference (AC5)")
man = {json.loads(x)["sample_id"]: json.loads(x) for x in open("data/manifests/fleurs_en_hi_test.jsonl")}
ref_out = {r["sample_id"]: (r.get("output_text") or "").strip() for r in recs(svc[0])}
q3 = json.loads((svc[0] / "quality.json").read_text())["measured"]
print(f"P3 reference {svc[0].name}: chrF++ {q3['chrf_pp']:.2f} on 265 samples")
for e in ("p4-o1-dyn16-sweep", "p4-o1-static16-sweep", "p4-o1-dyn16-censored", "p4-o1-static16-censored", "p4-o1-bringup",
          "p4-baseline-validation-relaxed"):
    same, n, d = 0, 0, []
    for rd in runs(e):
        rr_ = recs(rd)
        hyp = [(r.get("output_text") or "").strip() for r in rr_]
        ref = [man[r["sample_id"]]["hi_ref"].strip() for r in rr_]
        p3h = [ref_out[r["sample_id"]] for r in rr_]
        d.append(quality.chrf_pp(hyp, ref) - quality.chrf_pp(p3h, ref))
        same += sum(h == p for h, p in zip(hyp, p3h, strict=True))
        n += len(rr_)
    s0 = [summ(rd) for rd in runs(e)]
    print(f"{e}: chrF++ difference vs P3 outputs on the same samples, per run: min {min(d):+.3f}, median {st.median(d):+.3f}, max {max(d):+.3f}; "
          f"outputs identical to P3 for {same}/{n} requests ({same / n * 100:.1f} %); n_out mean {st.mean(s['output_len']['mean'] for s in s0):.2f}; "
          f"cap-hit max {max(s['cap_hit']['rate'] for s in s0)}")

# ---------------------------------------------------------------- AC6 profile
section("Profiled runs (AC6): per-step GPU breakdown (hta/step_breakdown.csv), dynamic(16, 0 ms) at 1 req/s")
steps = []
for rd in runs("p4-o1-dyn16-profile"):
    for x in csv.DictReader(open(rd / "hta" / "step_breakdown.csv")):
        x["run"] = rd.name
        steps.append(x)
    t = [x for x in csv.DictReader(open(rd / "hta" / "temporal_breakdown.csv"))][0]
    i = {x["idle_category"]: float(x["idle_time_ratio"]) for x in csv.DictReader(open(rd / "hta" / "idle_time_breakdown.csv"))}
    print(f"{rd.name}: HTA window idle {t['idle_time_pctg']} % (host wait {i.get('host_wait', 0) * 100:.0f} % of idle); profiled P95 TPOT "
          f"{summ(rd)['latency']['tpot_s']['p95'] * 1e3:.0f} ms (profiler overhead: never a latency point)")
grp = defaultdict(list)
for x in steps:
    grp[(x["kind"], int(x["batch"]))].append(x)
print("kind, B | steps | GPU span | kernels busy | gemm | attn | copy | cat | other | idle (all ms, medians) | kernels/step")
for (k, b), v in sorted(grp.items()):
    med = lambda f, v=v: st.median(float(x[f]) for x in v) / 1e3  # noqa: E731
    print(f"{k} B={b} | {len(v)} | {med('gpu_span_us'):.1f} | {med('busy_us'):.1f} | {med('gemm_us'):.1f} | {med('attn_us'):.1f} | "
          f"{med('copy_us'):.1f} | {med('cat_us'):.1f} | {med('other_us'):.1f} | {med('idle_us'):.1f} | {st.median(int(x['n_kernels']) for x in v)}")
dec = sorted((b, st.median((float(x["attn_us"]) + float(x["copy_us"]) + float(x["cat_us"])) for x in v) / 1e3,
              st.median(float(x["gemm_us"]) for x in v) / 1e3) for (k, b), v in grp.items() if k == "decode")
bs_, kv_ = [d[0] for d in dec], [d[1] for d in dec]
mb, mk = st.mean(bs_), st.mean(kv_)
slope = sum((b - mb) * (y - mk) for b, y in zip(bs_, kv_, strict=True)) / sum((b - mb) ** 2 for b in bs_)
print(f"decode: attention-path kernels (attn + copy + cat) grow {slope:.2f} ms per added sequence (LSQ over B {bs_}); "
      f"GEMM stays {min(d[2] for d in dec):.1f}-{max(d[2] for d in dec):.1f} ms (weight-read roofline {w_ms:.1f} ms on the batchbench card, a prediction)")
ctx = st.median(b["prompt_max"] + b["decode_steps"] / 2 for rd in runs("p4-o1-dyn16-sweep") for b in figures.server_batches(rd))
kv_seq = ctx * KV
print(f"per sequence at the sweeps' median context {ctx:.0f} tokens: KV cache {kv_seq / 1e6:.1f} MB; eager-path traffic estimate "
      f"(cat 2x + GQA expansion 1+3x + attention reads 3x = 9x) {9 * kv_seq / 1e6:.0f} MB -> {9 * kv_seq / (f1['roofs']['bw_gbps'] * 1e9) * 1e3:.2f} ms at "
      f"{f1['roofs']['bw_gbps']:.1f} GB/s (prediction) vs {slope:.2f} ms measured")
srv = defaultdict(list)
for e in ("p4-o1-dyn16-sweep", "p4-o1-static16-sweep"):
    for rd in runs(e):
        for b in figures.server_batches(rd):
            if b.get("step_ms_p50"):
                srv[b["batch_size"]].append(b["step_ms_p50"])
print("unprofiled server decode step (median of per-batch medians, sweep runs) vs profiled kernel busy at the same B:")
for b in sorted(srv):
    kb = [float(x["busy_us"]) / 1e3 for x in steps if x["kind"] == "decode" and int(x["batch"]) == b]
    extra = f"; kernels busy {st.median(kb):.1f} ms -> GPU idle inside the step ~{st.median(srv[b]) - st.median(kb):.1f} ms (inference)" if kb else ""
    print(f"  B={b}: {st.median(srv[b]):.1f} ms over {len(srv[b])} batches{extra}")
