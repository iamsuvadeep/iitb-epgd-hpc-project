"""Per-phase roofline figures (R3–R7): where each phase's measured work sits against the roofs of the card it ran on.

Every point is **arithmetic from measured inputs** (never a new measurement): FLOPs and bytes come from the model's
size and the measured lengths, time comes from a measured latency or throughput, and the roofs come from the
``llmserve roofs`` run on the **same card** closest in time (``roofline.roofs_for``).

Point kinds (``figure_specs.ROOFLINE_PHASES``):

- ``b1``: batch-1 decode of a service-time experiment. FLOPs per token = 2N/tp; bytes = W + ctx·kv/tp, with
  ctx = mean prompt + half the mean output (the average decode position); time = median over runs of P50 TPOT.
- ``prefill``: the zero-load prefill of a service-time experiment. FLOPs = 2N·L, bytes = W + L·kv (L = mean prompt);
  time = median P50 TTFT. TTFT includes request handling, so this is a lower bound on the prefill's own FLOP/s.
- ``batchbench``: the offline batch sweep of P4 (``figures.f1_table``): FLOPs = 2N·B per step, bytes from
  ``roofline.decode_step``, time = median all-rows-active step.
- ``capacity``: the runs at a sweep's capacity point. Concurrent decoding streams B = output tokens/s × P50 TPOT
  (Little's law); per-GPU FLOP/s = (2N/tp) × output tokens/s; bytes per step = W + B·ctx·kv/tp. Prefill FLOPs are left
  out, so the point slightly understates the work done.
- ``encoder``: the Whisper encoder in ``asrbench``: FLOPs per clip from the model shape (fixed 30 s window), bytes =
  encoder weights; time = median encoder time per batch.

W per GPU comes from the run itself: ``backend.before.load.weight_bytes`` (Hugging Face backends) or vLLM's
``server_facts.weights_gb`` (GiB, per GPU under tensor parallelism). N is read from the P3 reference run for LLM-S;
for LLM-L it is the FP16 weight bytes of the TP=2 run ÷ 2 B × tp.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from llmserve.analysis import roofline
from llmserve.analysis.citations import RUN_RE

GIB = 2**30


def _runs(results: Path, exp: str) -> list[Path]:
    d = results / exp
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_dir() and RUN_RE.fullmatch(p.name))


def _summary(rd: Path) -> dict:
    return json.loads((rd / "summary.json").read_text())


def _med(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def weight_bytes_of(summary: dict) -> float | None:
    """Weight bytes per GPU, as the server reported them."""
    b = summary.get("backend") or {}
    sf = b.get("server_facts") or {}
    if sf.get("weights_gb"):
        return float(sf["weights_gb"]) * GIB
    load = (b.get("before") or {}).get("load") or {}
    return float(load["weight_bytes"]) if load.get("weight_bytes") else None


def prompt_mean(results: Path) -> float:
    w = json.loads((results / "workload" / "fleurs_en_hi_test.stats.json").read_text())
    return float(w["tokens"]["llm_s"]["prompt_tokens"]["mean"])


def model_params(results: Path, model: dict) -> float:
    """Parameter count N (all GPUs together)."""
    if "params_from" in model:
        rd = results / model["params_from"]
        return float(_summary(rd)["backend"]["before"]["load"]["n_params"])
    rd = _runs(results, model["fp16_weights_from"])[0]
    return weight_bytes_of(_summary(rd)) / 2.0 * model["tp_of_weights_from"]


def _point(label: str, flops: float, byts: float, seconds: float, rd: Path, **extra) -> dict:
    return {"label": label, "intensity": flops / byts, "tflops": flops / seconds / 1e12, "flops": flops,
            "bytes": byts, "seconds": seconds, "run": f"{rd.parent.name}/{rd.name}", **extra}


def points_for(results: Path, spec: dict, models: dict, encoder: dict) -> list[dict]:
    kind, label = spec["kind"], spec["label"]
    m = models.get(spec.get("model", "llm_s"), {})
    tp = spec.get("tp", 1)
    kv = m.get("kv_bytes_per_token", 0) / tp
    if kind in ("b1", "prefill"):
        runs = [rd for rd in _runs(results, spec["exp"]) if (rd / "summary.json").exists()]
        if not runs:
            return []
        n = model_params(results, m) / tp
        sums = [_summary(rd) for rd in runs]
        w = weight_bytes_of(sums[0])
        lp = prompt_mean(results)
        if kind == "b1":
            t = _med([s["latency"]["tpot_s"]["p50"] for s in sums])
            ctx = lp + _med([s["output_len"]["mean"] for s in sums]) / 2
            return [_point(label, 2 * n, w + ctx * kv, t, runs[0], batch=1, n_runs=len(runs))]
        t = _med([s["latency"]["ttft_s"]["p50"] for s in sums])
        return [_point(label, 2 * n * lp, w + lp * kv, t, runs[0], tokens=lp, n_runs=len(runs),
                       note="TTFT includes request handling")]
    if kind == "capacity":
        sw = results / spec["exp"] / "sweep.json"
        if not sw.exists():
            return []
        s = json.loads(sw.read_text())
        pt = next((p for p in s["points"] if p["rate_rps"] == s.get("capacity_rps")), None)
        if pt is None:
            return []
        runs = [results / spec["exp"] / r for r in pt["run_ids"]]
        sums = [_summary(rd) for rd in runs if (rd / "summary.json").exists()]
        if not sums:
            return []
        n = model_params(results, m) / tp
        w = weight_bytes_of(sums[0]) if spec.get("weights_from") is None else \
            weight_bytes_of(_summary(_runs(results, spec["weights_from"])[0]))
        tok_s = _med([x["output_tokens_per_s"] for x in sums])
        tpot = _med([x["latency"]["tpot_s"]["p50"] for x in sums])
        streams = tok_s * tpot
        ctx = prompt_mean(results) + _med([x["output_len"]["mean"] for x in sums]) / 2
        flops_step, bytes_step = 2 * n * streams, w + streams * ctx * kv
        return [_point(label, flops_step, bytes_step, tpot, runs[0], streams=streams, tok_s=tok_s,
                       rate_rps=pt["rate_rps"], users=s.get("capacity_users"), tier=s.get("tier"))]
    if kind == "batchbench":
        from llmserve.analysis import figures

        rd = results / spec["run"]
        if not (rd / "batchbench.json").exists():
            return []
        bb = json.loads((rd / "batchbench.json").read_text())
        t = figures.f1_table(results, rd)
        out = []
        for r in t["rows"]:
            b, step = r["batch_size"], r["step_full_ms"]["median"]
            if step is None or b not in spec.get("batches", [b]):
                continue
            byts = bb["weight_bytes"] + b * r["ctx"] * bb["kv_bytes_per_token"]
            out.append(_point(f"{label} B={b}", 2 * bb["n_params"] * b, byts, step / 1e3, rd, batch=b, series=label))
        return out
    if kind == "encoder":
        rd = results / spec["run"]
        if not (rd / "asrbench.json").exists():
            return []
        a = json.loads((rd / "asrbench.json").read_text())
        d, layers, t_pos = encoder["d_model"], encoder["layers"], encoder["positions"]
        params = 12 * d * d * layers
        flops_clip = 2 * params * t_pos + 4 * t_pos * t_pos * d * layers
        out = []
        for g in a["groups"][spec.get("group", "short")]:
            if g["oom"] or g["batch_size"] not in spec["batches"]:
                continue
            ms = _med([r["encoder_ms"] for r in g["repeats"]])
            b = g["batch_size"]
            out.append(_point(f"{label} B={b}", flops_clip * b, params * 2.0, ms / 1e3, rd, batch=b, series=label))
        return out
    raise ValueError(f"unknown roofline point kind {kind!r}")


def phase_table(results: Path, phase: dict, models: dict, encoder: dict) -> dict | None:
    """Every point of one phase, with each point's attainable roof and its fraction of it."""
    from llmserve.analysis import figures

    pts = []
    for spec in phase["points"]:
        try:
            pts.extend(points_for(results, spec, models, encoder))
        except (KeyError, IndexError, FileNotFoundError, TypeError):
            continue  # an input this point needs is not in results/: skip it, as the other figures do
    if not pts:
        return None
    roofs, how = roofline.roofs_for(results, results / pts[0]["run"])
    if roofs is None:
        return None
    card = roofs.card
    rj = json.loads((results / roofs.exp_id / roofs.run_id / "roofs.json").read_text())
    read_bw = rj["roofs"].get("read_bandwidth_gbps")
    # SPEC 8.4 (v1.7) 60 s sustained test of this card, when the roofs run has one (P7 on); older runs do not
    s60 = next((s for s in rj.get("sustained") or [] if s.get("uuid") == card), None)
    ridge = roofs.tflops_burst * 1e3 / roofs.bw_gbps
    for p in pts:
        p["card"] = figures.run_card(results, results / p["run"])
        p["same_card"] = p["card"] == card
        attain = min(p["intensity"] * roofs.bw_gbps / 1e3, roofs.tflops_burst)
        p["attainable_tflops"] = attain
        p["frac_of_roof"] = p["tflops"] / attain
        p["bound"] = "memory" if p["intensity"] < ridge else "compute"
        # right of the ridge the large-matmul rate (n = 8192, short test) is a more realistic ceiling than the burst
        p["frac_of_large_matmul"] = p["tflops"] / min(p["intensity"] * roofs.bw_gbps / 1e3,
                                                      roofs.tflops_sustained)
        if s60:
            p["frac_of_sustained_60s"] = p["tflops"] / min(p["intensity"] * roofs.bw_gbps / 1e3, s60["tflops"])
    return {"phase": phase["phase"], "title": phase["title"], "points": pts, "card": card, "roofs_match": how,
            "roofs": {"copy_gbps": roofs.bw_gbps, "read_gbps": read_bw, "burst_tflops": roofs.tflops_burst,
                      "large_matmul_tflops": roofs.tflops_sustained, "run": f"{roofs.exp_id}/{roofs.run_id}",
                      "ridge_flop_per_byte": ridge,
                      "sustained_60s_tflops": s60["tflops"] if s60 else None,
                      "sustained_60s_sm_clock_mhz": s60.get("sm_clock_mhz_p50") if s60 else None},
            "note": "every point is arithmetic: FLOPs and bytes from model size and measured lengths, time measured"}


def plot_phase(t: dict, out: Path) -> Path:
    from llmserve.analysis.figures import GRID, INK, INK2, MARKERS, SERIES, SURFACE, _mpl, _save

    plt = _mpl()
    fig, ax = plt.subplots(figsize=(9.5, 6.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    r = t["roofs"]
    xs = [0.3, max(8000.0, 2.5 * max(p["intensity"] for p in t["points"]))]
    import numpy as np

    grid = np.logspace(np.log10(xs[0]), np.log10(xs[1]), 400)
    ax.plot(grid, np.minimum(grid * r["copy_gbps"] / 1e3, r["burst_tflops"]), color=INK, lw=1.8, zorder=2,
            label=f"roof: copy {r['copy_gbps']:.0f} GB/s, burst FP16 {r['burst_tflops']:.1f} TFLOP/s")
    if r.get("read_gbps"):
        ax.plot(grid, np.minimum(grid * r["read_gbps"] / 1e3, r["burst_tflops"]), color=INK2, lw=1, ls="--",
                zorder=2, label=f"streaming-read roof {r['read_gbps']:.0f} GB/s")
    ax.axhline(r["large_matmul_tflops"], color=INK2, lw=1, ls=":", zorder=2,
               label=f"large-matmul FP16 rate {r['large_matmul_tflops']:.1f} TFLOP/s (8192³, short test)")
    if r.get("sustained_60s_tflops"):
        ax.axhline(r["sustained_60s_tflops"], color=INK2, lw=1, ls="-.", zorder=2,
                   label=f"60 s sustained FP16 matmul {r['sustained_60s_tflops']:.1f} TFLOP/s (power-capped)")
    ridge = r["ridge_flop_per_byte"]
    ax.axvline(ridge, color=GRID, lw=1, zorder=1)
    ax.annotate(f"ridge {ridge:.0f} FLOP/B", xy=(ridge, r["burst_tflops"] * 1.15), ha="center", fontsize=7.5,
                color=INK2)
    series: dict[str, list[dict]] = {}
    for p in t["points"]:
        series.setdefault(p.get("series", p["label"]), []).append(p)
    for k, (name, ps) in enumerate(series.items()):
        palette = SERIES + ["#4a90a4", "#7a5c3a"]
        c, mk = palette[k % len(palette)], MARKERS[k % len(MARKERS)]
        x, y = [p["intensity"] for p in ps], [p["tflops"] for p in ps]
        if len(ps) > 1:
            ax.plot(x, y, color=c, lw=1.2, zorder=3)
        face = [c if p["same_card"] else SURFACE for p in ps]
        ax.scatter(x, y, s=52, c=face, edgecolors=c, linewidths=1.4, marker=mk, zorder=4,
                   label=name + ("" if all(p["same_card"] for p in ps) else " (hollow: another card)"))
        for p in ps:
            pct = f"{100 * p['frac_of_roof']:.0f} %"
            if p["bound"] == "compute":
                pct += f" ({100 * p['frac_of_large_matmul']:.0f} % of large-matmul)"
            if "series" not in p:
                tag = pct
            elif p is ps[0] or p is ps[-1]:
                tag = f"B={p['batch']}: {pct}"
            else:
                tag = f"B={p['batch']}"
            last = "series" in p and len(ps) > 1 and p is ps[-1] and p["bound"] == "compute"
            ax.annotate(tag, xy=(p["intensity"], p["tflops"]), xytext=(-6, -14) if last else (6, -10),
                        textcoords="offset points", ha="right" if last else "left", fontsize=7.5, color=c)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*xs)
    ax.set_ylim(0.02, r["burst_tflops"] * 2.2)
    ax.set_xlabel("arithmetic intensity (FLOP per byte moved from DRAM)")
    ax.set_ylabel("achieved TFLOP/s (per GPU)")
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    sub = f"roofs: {t['roofs_match']}"
    if r.get("sustained_60s_sm_clock_mhz"):
        sub += f"; 60 s sustained SM clock {r['sustained_60s_sm_clock_mhz']:.0f} MHz"
    fig.suptitle(f"{t['title']}\n{sub}", fontsize=10, color=INK)
    import textwrap

    note = ("Points are arithmetic from measured inputs: FLOPs and bytes from the model size and measured lengths, "
            "time from the measured latency or throughput. Labels give each point's share of the attainable roof at "
            "its intensity (right of the ridge also of the large-matmul rate).")
    if any(p.get("series", "").startswith("Whisper") for p in t["points"]):
        note += " Encoder bytes count weights only (activations omitted), so its intensity is an upper bound."
    if any(p["label"].endswith("at capacity") for p in t["points"]):
        note += (" At-capacity points: streams = output tokens/s × P50 TPOT (Little's law), FLOPs = decode only "
                 "(prefill left out).")
    fig.text(0.5, 0.01, textwrap.fill(note, 150),
             ha="center", va="bottom", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.075, 1, 0.94))
    return _save(fig, out)


def make(results: Path, out_dir: Path) -> tuple[list[Path], dict]:
    from llmserve.analysis import figure_specs

    written, index = [], {}
    for phase in figure_specs.ROOFLINE_PHASES:
        t = phase_table(results, phase, figure_specs.ROOFLINE_MODELS, figure_specs.WHISPER_ENCODER)
        if t is None:
            continue
        path = plot_phase(t, out_dir / f"R_roofline_{phase['phase'].lower()}.png")
        written.append(path)
        index[path.name] = t
    return written, index
