# ruff: noqa: E501
"""Derived numbers for docs/analysis/P3-baseline.md, recomputed from committed run directories only.

Run from the repo root:  .venv/bin/python docs/analysis/p3_evidence.py > docs/analysis/P3-baseline-evidence.txt
Nothing here is measured anew; every value is a function of files under results/ (run IDs printed next to it).
The M/G/1 numbers are a *prediction* (analytic queueing model fed with the measured service times).
"""

from __future__ import annotations

import csv
import glob
import gzip
import json
import re
import statistics as st
from pathlib import Path

import numpy as np

R = Path("results")


def jl(p):
    return [json.loads(x) for x in open(p)]


def runs(exp):
    return sorted(p for p in glob.glob(str(R / exp / "2*")) if Path(p).is_dir())


def rid(p):
    return Path(p).name


def q(xs, p):
    return float(np.quantile(np.asarray(xs, dtype=float), p))


def gpu_rows(run_dir, device="0"):
    p = Path(run_dir) / "gpu.csv"
    f = open(p) if p.exists() else gzip.open(str(p) + ".gz", "rt")
    return [r for r in csv.DictReader(f) if r["device"] == device]


def col(rows, k):
    return [float(r[k]) for r in rows if r[k] not in ("", None)]


def section(t):
    print(f"\n## {t}")


# ---------------------------------------------------------------- roofs
section("Roofs (results/p3-roofs)")
roofs = {}
for d in runs("p3-roofs"):
    j = json.load(open(Path(d) / "roofs.json"))
    mm = {n: round(v["tflops"]["median"], 2) for n, v in j["matmul"].items()}
    roofs[rid(d)] = j
    print(f"{rid(d)}: copy {j['roofs']['bandwidth_gbps']:.1f} GB/s, read {j['roofs']['read_bandwidth_gbps']:.1f} GB/s, "
          f"matmul TFLOP/s by n {mm}")
    g = gpu_rows(d)
    busy = [r for r in g if float(r["gpu_util_pct"]) >= 99]
    if busy:
        print(f"  device 0 while gpu_util >= 99 % (matmul phase): {len(busy)} samples, SM clock p50 "
              f"{st.median(col(busy, 'sm_clock_mhz')):.0f} MHz (min {min(col(busy, 'sm_clock_mhz')):.0f}, max "
              f"{max(col(busy, 'sm_clock_mhz')):.0f}), power p50 {st.median(col(busy, 'power_w')):.1f} W")
first = roofs[sorted(roofs)[0]]
BW = first["roofs"]["bandwidth_gbps"] * 1e9
BW_READ = first["roofs"]["read_bandwidth_gbps"] * 1e9
TF_BURST = first["roofs"]["fp16_tflops"] * 1e12
TF_SUST = first["matmul"]["8192"]["tflops"]["median"] * 1e12
print(f"roofs used below (same session as batch A, run {sorted(roofs)[0]}): copy {BW / 1e9:.1f} GB/s, read "
      f"{BW_READ / 1e9:.1f} GB/s, matmul burst (n=2048) {TF_BURST / 1e12:.2f}, sustained (n=8192) "
      f"{TF_SUST / 1e12:.2f} TFLOP/s")

# ---------------------------------------------------------------- service time + H1
section("Service-time runs (results/p3-baseline-svc) and H1")
svc = runs("p3-baseline-svc")
summ = [json.load(open(Path(d) / "summary.json")) for d in svc]
load = summ[0]["backend"]["before"]["load"]
WB = load["weight_bytes"]
print(f"weights: {load['n_params']} params, {WB} bytes FP16 (backend /stats, run {rid(svc[0])})")
tpot50 = [s["latency"]["tpot_s"]["p50"] for s in summ]
tpot_med = st.median(tpot50)
for name, bw in (("copy", BW), ("read", BW_READ)):
    pred = WB / bw
    print(f"H1 prediction ({name} roof): {WB / 1e9:.3f} GB / {bw / 1e9:.1f} GB/s = {pred * 1e3:.1f} ms per token; "
          f"measured TPOT P50 (median of 3 runs {[round(x * 1e3, 2) for x in tpot50]} ms) = {tpot_med * 1e3:.2f} ms "
          f"-> ratio {tpot_med / pred:.3f}")
ttft50 = [s["latency"]["ttft_s"]["p50"] for s in summ]
e2e50 = [s["latency"]["e2e_s"]["p50"] for s in summ]
print(f"TTFT P50 by run {[round(x, 4) for x in ttft50]} s; E2E P50 by run {[round(x, 3) for x in e2e50]} s")
for d in svc[:1]:
    g = gpu_rows(d)
    act = [r for r in g if float(r["gpu_util_pct"]) > 0]
    print(f"telemetry device 0, run {rid(d)} (whole run, {len(g)} samples): gpu_util p50 "
          f"{st.median(col(g, 'gpu_util_pct')):.0f} %, power p50 {st.median(col(g, 'power_w')):.1f} W, SM clock p50 "
          f"{st.median(col(g, 'sm_clock_mhz')):.0f} MHz (p10 {q(col(g, 'sm_clock_mhz'), .1):.0f}, p90 "
          f"{q(col(g, 'sm_clock_mhz'), .9):.0f}), memory used max {max(col(g, 'mem_used_mb')):.0f} MB; "
          f"samples with util > 0: {len(act) / len(g):.3f}")
    print(f"  summary.json gpu block of the same run (averages devices {summ[0]['gpu']['devices']}): util mean "
          f"{summ[0]['gpu']['gpu_util_mean_pct']:.1f} %, SM clock mean {summ[0]['gpu']['sm_clock_mean_mhz']:.0f} MHz "
          f"<- diluted by the idle second T4 (fixed for later runs)")

# ---------------------------------------------------------------- prefill
section("Prefill (TTFT) prediction")
ws = json.load(open(R / "workload/fleurs_en_hi_test.stats.json"))["tokens"]["llm_s"]
ptok = ws["prompt_tokens"]["mean"]
flops = 2 * load["n_params"] * ptok
print(f"prompt tokens mean {ptok} (results/workload/fleurs_en_hi_test.stats.json, llm_s); FLOPs ~ 2 x params x "
      f"tokens = {flops / 1e12:.2f} TFLOP")
print(f"  compute time at burst roof {flops / TF_BURST * 1e3:.0f} ms, at sustained roof {flops / TF_SUST * 1e3:.0f} ms; "
      f"weight read {WB / BW * 1e3:.0f} ms; arithmetic intensity {flops / WB:.0f} FLOP/byte vs ridge "
      f"{TF_BURST / BW:.0f} (burst) / {TF_SUST / BW:.0f} (sustained)")

# ---------------------------------------------------------------- low load
section("Low-load runs (results/p3-baseline-lowload)")
rep = json.load(open(R / "p3-baseline-replay/replay.json"))
F = {p["sample_id"]: p["F"] for p in rep["inputs"]["per_sample"]}
S = {p["sample_id"]: p["S"] for p in rep["inputs"]["per_sample"]}
for d in runs("p3-baseline-lowload"):
    rows = [r for r in jl(Path(d) / "requests.jsonl") if not r["warmup"] and r["status"] == "ok"]
    allrows = jl(Path(d) / "requests.jsonl")
    # requests that found the server idle: previous request finished before this one was sent
    idle, waited = [], 0
    for prev, r in zip(allrows, allrows[1:], strict=False):
        if r["warmup"] or r["status"] != "ok":
            continue
        if prev["t_last_ns"] and prev["t_last_ns"] < r["t_send_ns"]:
            idle.append((r["t_first_ns"] - r["t_send_ns"]) / 1e9 - F[r["sample_id"]])
        else:
            waited += 1
    dec = [((r["t_last_ns"] - r["t_first_ns"]) / 1e9) / (S[r["sample_id"]] - F[r["sample_id"]]) - 1
           for r in rows if S[r["sample_id"]] > F[r["sample_id"]]]
    s = json.load(open(Path(d) / "summary.json"))
    g = gpu_rows(d)
    print(f"  {rid(d)}: decode time (last - first token) vs service-time S - F of the same sample: median "
          f"{st.median(dec) * 100:+.1f} % (p10 {q(dec, .1) * 100:+.1f}, p90 {q(dec, .9) * 100:+.1f})")
    print(f"{rid(d)}: P95 TTFT {s['latency']['ttft_s']['p95']:.3f} s, P50 TTFT {s['latency']['ttft_s']['p50']:.4f} s; "
          f"{len(idle)} measured requests found the server idle, {waited} arrived while busy; idle-server TTFT minus "
          f"service-time F of the same sample: median {st.median(idle) * 1e3:+.1f} ms (p10 {q(idle, .1) * 1e3:+.1f}, "
          f"p90 {q(idle, .9) * 1e3:+.1f}); SM clock p50 over the run {st.median(col(g, 'sm_clock_mhz')):.0f} MHz, "
          f"gpu_util>0 share {sum(1 for r in g if float(r['gpu_util_pct']) > 0) / len(g):.3f}")

# ---------------------------------------------------------------- profile
section("Profiled runs (results/p3-baseline-profile)")
for d in runs("p3-baseline-profile"):
    kb = json.load(open(Path(d) / "hta/kernel_busy.json"))["serving.pt.trace.json.gz"]
    log = open(Path(d) / "server.log").read()
    m = re.search(r"window opened at t=([\d.]+) s.*?window closed at t=([\d.]+) s, (\d+) tokens inside", log, re.S)
    t_open, t_close, ntok = float(m.group(1)), float(m.group(2)), int(m.group(3))
    gemv16 = [k for k in kb["top_kernels"] if "gemvx" in k["name"] and "__half" in k["name"]]
    g_us = sum(k["total_us"] for k in gemv16)
    g_n = sum(k["count"] for k in gemv16)
    temporal = list(csv.DictReader(open(Path(d) / "hta/temporal_breakdown.csv")))[0]
    idle = {r["idle_category"]: float(r["idle_time_ratio"]) for r in csv.DictReader(open(Path(d) / "hta/idle_time_breakdown.csv"))}
    print(f"{rid(d)}: window {t_close - t_open:.3f} s, {ntok} decode tokens -> {(t_close - t_open) / ntok * 1e3:.1f} ms "
          f"per token with the profiler on")
    print(f"  kernel busy {kb['busy_frac']:.3f} of GPU span ({kb['gpu_busy_us'] / ntok / 1e3:.1f} ms kernel time per "
          f"token); HTA temporal: idle {temporal['idle_time_pctg']} %, compute {temporal['compute_time_pctg']} %; "
          f"HTA idle breakdown {idle}")
    print(f"  {kb['n_kernels']} kernels = {kb['n_kernels'] / ntok:.0f} per token; median kernel {kb['kernel_dur_us_median']:.1f} us, "
          f"median gap {kb['gap_us_median']:.1f} us; cudaLaunchKernel CPU mean {kb['launch_cpu_us_mean']:.1f} us")
    print(f"  FP16 gemv: {g_n} launches ({g_n / ntok:.1f} per token), {g_us / ntok / 1e3:.2f} ms per token -> "
          f"{WB / (g_us / ntok / 1e6) / 1e9:.0f} GB/s if each token's gemvs read all weights once "
          f"({WB / (g_us / ntok / 1e6) / BW:.2f} x copy roof, {WB / (g_us / ntok / 1e6) / BW_READ:.2f} x read roof); "
          f"share of kernel time {g_us / kb['gpu_busy_us']:.3f}")
    rows = jl(Path(d) / "requests.jsonl")
    t0 = rows[0]["t_first_ns"]
    before, after = [], []
    for r in rows:
        c = r["chunk_times_ns"]
        if len(c) < 3:
            continue
        gaps = [(b - a) / 1e6 for a, b in zip(c, c[1:], strict=False)]
        if (c[-1] - t0) / 1e9 < t_open:
            before.append(st.median(gaps))
        elif (c[0] - t0) / 1e9 > t_close:
            after.append(st.median(gaps))
    print(f"  per-request median inter-token gap: requests finished before the window {len(before)} -> "
          f"{st.median(before):.1f} ms; requests started after the window {len(after)} -> {st.median(after):.1f} ms")
    g = gpu_rows(d)
    print(f"  telemetry device 0: gpu_util p50 {st.median(col(g, 'gpu_util_pct')):.0f} % over the run "
          f"(svc runs: ~90 %)")

# ---------------------------------------------------------------- queueing
section("Queueing: M/G/1 prediction from the measured service times (a PREDICTION)")
s_arr = np.array([p["S"] for p in rep["inputs"]["per_sample"]])
f_arr = np.array([p["F"] for p in rep["inputs"]["per_sample"]])
ES, ES2 = s_arr.mean(), (s_arr**2).mean()
print(f"per-sample S over 265 test samples: mean {ES:.3f} s, P50 {np.median(s_arr):.3f}, P95 {q(s_arr, .95):.3f}, "
      f"max {s_arr.max():.3f}; E[S^2] {ES2:.3f} s^2; mean residual E[S^2]/(2E[S]) {ES2 / (2 * ES):.3f} s; "
      f"F mean {f_arr.mean():.4f} s")
rng = np.random.default_rng(0)
# equilibrium residual-service distribution: density P(S > x)/E[S]  <=> size-biased S times U(0,1)
nmc = 400_000
size_biased = rng.choice(s_arr, size=nmc, p=s_arr / s_arr.sum())
resid = size_biased * rng.random(nmc)
print(f"P(residual > 0.89 s) = {np.mean(resid > 0.89):.3f}")


def p_ttft_over(lam, t=1.0, n=200_000, seed=1):
    """Pollaczek-Khinchine (Benes) form: W = sum of K residuals, K ~ Geometric, P(K=k) = (1-rho) rho^k."""
    rho = lam * ES
    r = np.random.default_rng(seed)
    k = r.geometric(1 - rho, size=n) - 1
    w = np.array([resid[r.integers(0, nmc, size=kk)].sum() if kk else 0.0 for kk in k])
    ttft = w + r.choice(f_arr, size=n)
    return float(np.mean(ttft > t)), float(np.quantile(ttft, 0.95)), rho


lo, hi = 0.005, 0.2
for _ in range(30):
    mid = (lo * hi) ** 0.5
    if p_ttft_over(mid)[0] <= 0.05:
        lo = mid
    else:
        hi = mid
p, p95, rho = p_ttft_over(lo)
print(f"M/G/1 steady-state capacity (P(TTFT > 1 s) <= 5 %): lambda = {lo:.4f} req/s = {10 * lo:.3f} users, rho "
      f"{rho:.3f}; P95 TTFT there {p95:.3f} s")
unc = rep["capacity_uncalibrated"]
print(f"replay capacity, UNcalibrated (back-to-back inputs, the same inputs as the M/G/1 model above): "
      f"{unc['capacity_rps']:.4f} req/s, rho {unc['capacity_rps'] * ES:.3f}")
cap = rep["capacity"]
print(f"replay capacity, calibrated (SPEC 7.5 v1.3, reported; finite 265-request trace, seed 1): {cap['capacity_rps']:.4f} req/s, rho "
      f"{cap['capacity_rps'] * ES:.3f}; 20-seed spread of P95 TTFT at that rate: p10 {cap['spread']['ttft_p95_p10_s']:.3f}, "
      f"p50 {cap['spread']['ttft_p95_p50_s']:.3f}, p90 {cap['spread']['ttft_p95_p90_s']:.3f} s; share of seeds meeting "
      f"the TTFT SLO {cap['spread']['share_of_seeds_meeting_ttft']}")
for lam in (0.0251, 0.05):
    pp, p95, rho = p_ttft_over(lam)
    print(f"M/G/1 at lambda {lam}: rho {rho:.3f}, P(wait > 0) = rho, P(TTFT > 1 s) {pp:.3f}, P95 TTFT {p95:.3f} s")

# ---------------------------------------------------------------- output length
section("Output length and cap-hit (AC4, SPEC 5.4 reference)")
s0 = summ[0]
ref = ws["hi_ref_tokens"]
print(f"service-time runs {[rid(d) for d in svc]}: n_out mean {s0['output_len']['mean']:.2f}, P50 "
      f"{s0['output_len']['p50']}, P95 {s0['output_len']['p95']:.1f}; cap-hit {s0['cap_hit']['rate']} (rule "
      f"{s0['cap_hit']['rule']}, max_new_tokens {s0['cap_hit']['max_new_tokens']}); identical in all 3: "
      f"{all(s['output_len'] == s0['output_len'] for s in summ)}")
print(f"reference Hindi under the Llama tokenizer: mean {ref['mean']}, P50 {ref['p50']}, P95 {ref['p95']} "
      f"-> output/reference mean ratio {s0['output_len']['mean'] / ref['mean']:.3f}")
qq = [json.load(open(Path(d) / "quality.json"))["measured"] for d in svc]
print(f"quality (measured, 265 test samples): chrF++ {qq[0]['chrf_pp']:.2f}, BLEU {qq[0]['bleu']:.2f}; identical in all 3: "
      f"{all(x == qq[0] for x in qq)}")
outs = [[r["output_text"] for r in jl(Path(d) / "requests.jsonl") if not r["warmup"]] for d in svc]
print(f"greedy determinism: output texts identical across the 3 service-time runs: "
      f"{outs[0] == outs[1] == outs[2]}")

# ---------------------------------------------------------------- validation (b) gap (CR-001)
section("Validation (b): why replay under-predicted (CR-001)")
from llmserve.analysis import metrics as mx  # noqa: E402
from llmserve.analysis.replay import lindley  # noqa: E402

vb = rep["validation"]["end_to_end"]["b"]
print(f"replay.json end-to-end (b): runs {vb.get('run_ids')}, predicted P95 TTFT uncalibrated "
      f"{vb['predicted_uncalibrated_ttft_p95_s']:.3f} s (the spec v1.2 check: "
      f"{'PASS' if vb['uncalibrated_check']['passed'] else 'FAIL'}), calibrated {vb['predicted_ttft_p95_s']:.3f} s; "
      f"measured {vb['measured_ttft_p95_s']:.3f} s, tolerance {vb['tolerance_s']:.3f} s, passed {vb['passed']}")
for vd in runs("p3-baseline-validation"):
    recs = jl(Path(vd) / "requests.jsonl")
    t0 = recs[0]["t_sched_ns"]
    arr = [(r["t_sched_ns"] - t0) / 1e9 for r in recs]
    fin = [(r["t_last_ns"] - t0) / 1e9 for r in recs]
    start, prev = [], -1e18
    for a, f_ in zip(arr, fin, strict=True):  # one-at-a-time server: starts when it is free and the request is there
        start.append(max(a, prev))
        prev = f_
    s_real = [f_ - s for f_, s in zip(fin, start, strict=True)]
    f_real = [(r["t_first_ns"] - t0) / 1e9 - s for r, s in zip(recs, start, strict=True)]
    meas = [i for i, r in enumerate(recs) if not r["warmup"]]
    q_svc = lindley(arr, [S[r["sample_id"]] for r in recs], [F[r["sample_id"]] for r in recs])
    q_own = lindley(arr, s_real, f_real)
    p = lambda xs, m=meas: mx.percentile([xs[i] for i in m], 95)  # noqa: E731
    ttft_meas = [mx.ttft_s(r) for r in recs]
    print(f"{rid(vd)}: P95 TTFT measured {p(ttft_meas):.4f} s; replay with service-time-run inputs {p(q_svc['ttft']):.4f} s; "
          f"replay with this run's own service times {p(q_own['ttft']):.4f} s")
    queued_svc = [i for i in meas if q_svc["start"][i] > arr[i]]
    queued_own = [i for i in meas if start[i] > arr[i]]
    print(f"  measured requests that queued: replay {len(queued_svc)}, real {len(queued_own)}, same set {queued_svc == queued_own}")
    ratio = [s_real[i] / S[recs[i]["sample_id"]] for i in meas]
    idle = [i for i in meas if start[i] == arr[i]]
    print(f"  service time real/svc: median {st.median(ratio):.3f}, mean {st.mean(ratio):.3f}; on idle-server starts: "
          f"S +{st.median([s_real[i] - S[recs[i]['sample_id']] for i in idle]):.3f} s, "
          f"F +{st.median([f_real[i] - F[recs[i]['sample_id']] for i in idle]):.3f} s (medians)")
    for i in queued_own:
        print(f"    queued #{i} {recs[i]['sample_id']}: wait replay {q_svc['start'][i] - arr[i]:.3f} s, real "
              f"{start[i] - arr[i]:.3f} s; TTFT replay {q_svc['ttft'][i]:.3f}, real {ttft_meas[i]:.3f}")
print("busy SM clock on device 0 (NVML samples with gpu_util >= 50 %), and the GPU UUIDs of each session:")
for d in runs("p3-baseline-svc")[:1] + runs("p3-baseline-lowload")[:1] + runs("p3-baseline-validation"):
    busy = [r for r in gpu_rows(d) if float(r["gpu_util_pct"]) >= 50]
    print(f"  {Path(d).parent.name}/{rid(d)}: SM clock p50 {st.median(col(busy, 'sm_clock_mhz')):.0f} MHz, power p50 "
          f"{st.median(col(busy, 'power_w')):.1f} W ({len(busy)} samples); TPOT P50 "
          f"{json.load(open(Path(d) / 'summary.json'))['latency']['tpot_s']['p50'] * 1e3:.1f} ms")
for env in ("p3a-env.txt", "p3b-env.txt"):
    uu = re.findall(r"GPU (\d): Tesla T4 \(UUID: (GPU-[0-9a-f]+)", (R / "kaggle-logs" / env).read_text())
    print(f"  results/kaggle-logs/{env}: {uu}")

# ---------------------------------------------------------------- open-loop drift, per run (a) and (b)
section("Open-loop service time vs back-to-back service time, per real run (CR-001)")
from llmserve.analysis.replay import replay_rows, search_capacity  # noqa: E402
from llmserve.workload import fleurs, traces  # noqa: E402


def drift(run_dir):
    recs = jl(Path(run_dir) / "requests.jsonl")
    t0 = recs[0]["t_sched_ns"]
    arr = [(r["t_sched_ns"] - t0) / 1e9 for r in recs]
    fin = [(r["t_last_ns"] - t0) / 1e9 for r in recs]
    first = [(r["t_first_ns"] - t0) / 1e9 for r in recs]
    start, prev = [], -1e18
    for a, f_ in zip(arr, fin, strict=True):
        start.append(max(a, prev))
        prev = f_
    m = [i for i, r in enumerate(recs) if not r["warmup"]]
    sid = [recs[i]["sample_id"] for i in m]
    s_ratio = st.median([(fin[i] - start[i]) / S[s] for i, s in zip(m, sid, strict=True)])
    f_delta = st.median([first[i] - start[i] - F[s] for i, s in zip(m, sid, strict=True)])
    dec = st.median([(fin[i] - first[i]) / (S[s] - F[s]) for i, s in zip(m, sid, strict=True)])
    return s_ratio, f_delta, dec


drifts = {}
for d in runs("p3-baseline-lowload") + runs("p3-baseline-validation"):
    drifts[rid(d)] = drift(d)
    sr, fd, dec = drifts[rid(d)]
    print(f"{Path(d).parent.name}/{rid(d)}: service time x{sr:.3f}, first token +{fd * 1e3:.0f} ms, decode part x{dec:.3f} "
          f"(medians over measured requests, vs back-to-back per-sample medians)")
a_ids = [rid(d) for d in runs("p3-baseline-lowload")]
cal_s = st.median(drifts[k][0] for k in a_ids)
cal_f = st.median(drifts[k][1] for k in a_ids)
print(f"calibration from (a) only (median of the 3 low-load runs, same card as the service-time runs): S x{cal_s:.3f}, "
      f"F +{cal_f * 1e3:.0f} ms")
mfile = fleurs.manifest_path(Path.cwd(), "test")
man, msha = fleurs.load_manifest(mfile), fleurs.sha256_file(mfile)
_, rows_b = traces.load_trace(R / "traces/text-r0.025-n120-s1-ec374b59.jsonl")
base = {p["sample_id"]: {"S": p["S"], "F": p["F"], "TPOT": p.get("TPOT")} for p in rep["inputs"]["per_sample"]}
slo_t = mx.SLOS["text"]
print("PREDICTIONS with UNIFORM scaling of every request (the CR-001 proposal as raised; superseded by the "
      "state-dependent calibration of spec v1.3, whose results are in the next section; not measurements):")
for name, sr, fd in [("back-to-back inputs as measured", 1.0, 0.0), ("calibrated by (a)", cal_s, cal_f),
                     ("scaled to the (b) run's own drift", *drifts[rid(runs("p3-baseline-validation")[0])][:2])]:
    t = {k: {**v, "S": v["S"] * sr, "F": v["F"] + fd} for k, v in base.items()}
    pb = replay_rows(rows_b, t, slo=slo_t)["ttft_p95_s"]
    cp = search_capacity(t, man, msha, n=265, seed=1, slo=slo_t, start_rps=0.01, rel_tol=0.02)["capacity_rps"]
    print(f"  {name:36s}: validation (b) P95 TTFT {pb:.3f} s vs measured {vb['measured_ttft_p95_s']:.3f} s "
          f"(error {pb - vb['measured_ttft_p95_s']:+.3f} s); capacity {cp:.4f} req/s = {10 * cp:.3f} users")


# ---------------------------------------------------------------- spec v1.3 replay.json (the reported result)
section("Spec v1.3 trace replay (results/p3-baseline-replay/replay.json, regenerated by `llmserve replay`)")
print(f"git commit {rep['git_commit']} (dirty {rep['git_dirty']}); outcome {rep['outcome']}; label: {rep['label']}")
c = rep["calibration"]
print(f"calibration (step 2a) from {c['source_exp']} idle starts only: k_S {c['k_S']:.4f}, d_F {c['d_F_s'] * 1e3:+.1f} ms")
for pr in c["per_run"]:
    print(f"  {pr['run_id']}: {pr['n_idle_measured']} idle starts, {pr['n_queued_measured']} queued; k_S {pr['k_S']:.4f}, "
          f"d_F {pr['d_F_s'] * 1e3:+.1f} ms")
print("(i) structure check, each run replayed with its own S_real/F_real (MUST, +-5 % or 0.05 s); per-request S error "
      "of the step-1 inputs vs S_real (median (pred - real)/real), uncalibrated -> calibrated:")
for r in rep["validation"]["structure"]["runs"]:
    e = r["s_error"]
    print(f"  {r['run_id']}: predicted {r['predicted_ttft_p95_s']:.4f} s vs measured {r['measured_ttft_p95_s']:.4f} s "
          f"(tol {r['tolerance_s']:.3f}) {'PASS' if r['passed'] else 'FAIL'}; same queued set {r['queued_same_as_replay']}; "
          f"idle n={e['idle']['calibrated']['n']}: {e['idle']['uncalibrated']['rel_error_median'] * 100:+.1f} % -> "
          f"{e['idle']['calibrated']['rel_error_median'] * 100:+.1f} %; queued n={e['queued']['calibrated']['n']}: "
          f"{e['queued']['uncalibrated']['rel_error_median'] * 100:+.1f} % (unchanged by design)")
for name in ("a", "b"):
    v = rep["validation"]["end_to_end"][name]
    print(f"(ii) end to end ({name}{', calibration source' if v.get('calibration_source') else ''}): runs {v['run_ids']}, "
          f"rate {v['rate_rps']}; predicted {v['predicted_ttft_p95_s']:.3f} s (uncalibrated "
          f"{v['predicted_uncalibrated_ttft_p95_s']:.3f}) vs measured {v['measured_ttft_p95_s']:.3f} s; error "
          f"{v['predicted_ttft_p95_s'] - v['measured_ttft_p95_s']:+.3f} s ({v['rel_error'] * 100:+.1f} %), tolerance "
          f"{v['tolerance_s']:.3f} s: {'PASS' if v['passed'] else 'FAIL'}" + (f"; WARNING {v['warning']}" if v.get("warning") else ""))
cb = rep["capacity_b_factors"]
print(f"(iii) capacity: calibrated {cap['capacity_rps']:.5f} req/s ({cap['capacity_users']:.3f} users); uncalibrated "
      f"{rep['capacity_uncalibrated']['capacity_rps']:.5f}; with (b)'s own factors (k_S {cb['factors']['k_S']:.4f}, "
      f"d_F {cb['factors']['d_F_s'] * 1e3:+.1f} ms) {cb['capacity_rps']:.5f}; range {cap['range_rps'][0]:.5f}-"
      f"{cap['range_rps'][1]:.5f} req/s, largest deviation {cap['range_rel'] * 100:.1f} % (limit 10 %)")
print(f"20-seed spread of P95 TTFT at the calibrated capacity: p10 {cap['spread']['ttft_p95_p10_s']:.3f}, p50 "
      f"{cap['spread']['ttft_p95_p50_s']:.3f}, p90 {cap['spread']['ttft_p95_p90_s']:.3f} s; share of seeds meeting the "
      f"TTFT SLO {cap['spread']['share_of_seeds_meeting_ttft']}")
fk = json.load(open(R / "p3-fake-replay/replay.json"))
print(f"fake-backend harness check (M1, results/p3-fake-replay/replay.json): k_S {fk['calibration']['k_S']:.4f}, "
      f"d_F {fk['calibration']['d_F_s'] * 1e3:+.1f} ms; (b) predicted {fk['validation']['end_to_end']['b']['predicted_ttft_p95_s']:.3f} s "
      f"vs measured {fk['validation']['end_to_end']['b']['measured_ttft_p95_s']:.3f} s; outcome {fk['outcome']}")

# ---------------------------------------------------------------- disclosure timeline (verifier P3 note 4)
section("Timeline of run (b) vs the idle-clock explanation (SPEC 7.5 v1.3 disclosure)")
import subprocess  # noqa: E402
from datetime import datetime, timedelta  # noqa: E402

for d in runs("p3-baseline-validation"):
    m = json.load(open(Path(d) / "meta.json"))
    recs = jl(Path(d) / "requests.jsonl")
    first_meas = next(r for r in recs if not r["warmup"])
    off = (first_meas["t_send_ns"] - recs[0]["t_send_ns"]) / 1e9
    start = datetime.strptime(m["start_utc"], "%Y-%m-%dT%H:%M:%SZ")
    print(f"{rid(d)}: run start {m['start_utc']}, end {m['end_utc']}; first measured request (i={first_meas['i']}) sent "
          f"{off:.1f} s after the first request, i.e. after {(start + timedelta(seconds=off)).strftime('%H:%M')} UTC "
          f"(a lower bound: the server load time before the first send is not added)")
for c in ("020aab6", "9aa6177"):
    out = subprocess.run(["git", "log", "-1", "--format=%cd %s", "--date=iso-strict", c], capture_output=True,
                         text=True).stdout.strip()
    print(f"commit {c}: {out}")
