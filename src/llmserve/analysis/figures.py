"""Figures from ``results/`` only (SPEC §9.3). ``llmserve figures`` writes PNGs to ``report/figures/``.

P2 provides **F2** (latency vs offered load). Later phases add F1, F3–F8 and Fq here (F6 and Fq in P8, from the
committed ``hta/`` CSVs and ``quality.json`` files).

F2 design: two panels side by side, never one plot with two y-axes, because TTFT and TPOT are different quantities.
x = offered load in users (N = 10 s × λ, SPEC §5.3; the top axis repeats it as λ in req/s). y = P95, log scale (queueing
makes TTFT grow by orders of magnitude near saturation). Markers = median over repeats; vertical bars = min–max.
Dashed grey lines = the SLO bounds. Hollow markers = points with fewer than 3 valid runs (sweep probes, SPEC §7.1).
One figure per (platform, model) group, so dev-model M1 numbers never share axes with T4 numbers (SPEC §10).
Trace-replay results (``results/<exp>/replay.json``, SPEC §7.5) join the group of their service-time runs and are drawn
differently from load runs (SPEC §7.5 Reporting): a dashed line with open diamonds (replayed P95 at each searched λ,
computed from service times, not a load run) and a dotted vertical capacity line labelled with the replay's label.
Microbenchmark runs (no ``summary.json``) and profiled runs (never latency points) are left out.
A series never mixes GPU cards: Kaggle hands out different physical T4s that differ in speed (SPEC §7.2 v1.3; P3's
two cards differed by ~35 % in busy SM clock). If a series spans several cards it is split, one curve per card,
labelled with the card's UUID prefix (``run_card``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from llmserve.analysis import aggregate, metrics

# Reference categorical palette (dataviz skill, light mode), fixed order: blue, orange, aqua, then three more for
# figures with many configurations (never drop a series for want of a colour).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd6", "#c99a06", "#d6457a"]
MARKERS = ["o", "s", "v", "P", "X", "h", "p"]  # no "^" (stopped early) and no "D" (trace replay): reserved in F2
BASELINE_COLOR = "#1baf7a"  # the one-at-a-time baseline (no batching policy) is aqua in every figure


def config_colors(labels) -> dict[str, str]:
    """One colour per configuration, the same in F2 and F3: the baseline (``hf_sequential``, no policy) is aqua;
    the others take the remaining palette colours in sorted order (dynamic before static), cycling if needed."""
    out, rest = {}, [c for c in SERIES if c != BASELINE_COLOR]
    others = sorted(x for x in set(labels) if "(" in x)
    for x in set(labels) - set(others):
        out[x] = BASELINE_COLOR
    for i, x in enumerate(others):
        out[x] = rest[i % len(rest)]
    return out


def replay_tag(cap: dict) -> str:
    """A replay capacity's status in words (SPEC 7.5 Outcomes)."""
    if cap.get("validated"):
        return "trace replay, validated"
    if cap.get("reportable"):
        return "trace replay, end-to-end check failed"
    return "trace replay, NOT reportable"
SURFACE, INK, INK2, GRID, SLO_INK = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0", "#8a8983"


def _experiments(results: Path) -> list[Path]:
    """Load-run experiments: every run dir has a summary.json (``llmserve roofs`` runs have roofs.json instead)."""
    out = []
    for p in sorted(results.iterdir()):
        if not p.is_dir() or p.name in ("traces", "workload"):
            continue
        rds = aggregate.run_dirs(p)
        if rds and all((rd / "summary.json").exists() for rd in rds):
            out.append(p)
    return out


def run_card(results: Path, run_dir: Path) -> str | None:
    """UUID of the GPU a run used: ``meta.json → hardware.backend_gpu`` (v1.3), else, for older Kaggle runs, the
    committed batch log in ``results/kaggle-logs/`` that lists the run, and that batch's ``<batch>-env.txt``
    (``nvidia-smi -L``). None when unknown (e.g. the Mac)."""
    meta = json.loads((run_dir / "meta.json").read_text())
    bg = (meta.get("hardware") or {}).get("backend_gpu")
    if bg and bg.get("uuid"):
        return bg["uuid"]
    logs = results / "kaggle-logs"
    if not logs.is_dir():
        return None
    from llmserve.telemetry.gpu import device_index

    backend = (meta.get("config") or {}).get("backend")
    idx = device_index(backend.get("device", "cuda") if isinstance(backend, dict) else "cuda") or "0"
    for log in sorted(logs.glob("*.log")):
        if run_dir.name not in log.read_text(errors="replace"):
            continue
        env = logs / f"{log.name.split('-')[0]}-env.txt"
        if env.exists():
            m = re.search(rf"^GPU {idx}: .*\(UUID: (GPU-[0-9a-fA-F-]+)\)", env.read_text(), re.MULTILINE)
            if m:
                return m.group(1)
    return None


def _card_label(uuid: str | None) -> str | None:
    return None if uuid is None else uuid[:12]


def group_model(models: list[dict]) -> str:
    """The model a run's figures are grouped by: its first model, except that a quantised checkpoint of LLM-S
    (role ``llm_s_int4``) joins its base model's figures, named by its tokenizer entry (P5: FP16 and INT4 share F2/F3;
    the configuration label says which weights a series used)."""
    first = models[0]
    base = first["id"]
    if str(first.get("role", "")).endswith("_int4"):
        tok = next((m for m in models if m.get("role") == "tokenizer"), None)
        if tok:
            base = tok["id"]
    asr = next((m for m in models if m.get("role") == "asr"), None)
    if asr:  # P6: speech runs (ASR + LLM, speech SLO) never share a figure with text runs
        return f"{base} + {asr['id']} (speech)"
    return base


def wrap_label(s: str, width: int = 70) -> str:
    """Legend text on several lines (P5: long experiment lists overflowed the F2 legend); never breaks inside a word."""
    import textwrap

    return "\n".join(textwrap.wrap(s, width, break_long_words=False, break_on_hyphens=False)) or s


def _profiled(exp: Path) -> bool:
    """Profiled runs carry a ``profile`` block: the profiler's overhead is in their latency (never a load point)."""
    meta = json.loads((aggregate.run_dirs(exp)[0] / "meta.json").read_text())
    return bool((meta.get("config") or {}).get("profile"))


def replay_tiers(r: dict) -> dict[str, dict]:
    """tier -> {capacity, per_rate, label, reportable} of a replay.json: v1.4 files have ``tiers``; v1.3 files are
    the strict tier at the top level."""
    if r.get("tiers"):
        return r["tiers"]
    return {"strict": {k: r.get(k) for k in ("capacity", "per_rate", "label", "reportable", "validated")}}


def f2_replays(results: Path) -> dict[tuple[str, str], list[dict]]:
    """(platform, model) -> trace-replay curves, from each ``results/<exp>/replay.json``; the group is taken from the
    replay's service-time runs. Several replays of the same service-time runs (P3's strict-only file, P4's two-tier
    file) are one curve: the newest file wins, since it re-derives the same strict numbers and adds the relaxed tier.
    Each tier contributes its own capacity line."""
    newest: dict[str, tuple[Path, dict]] = {}
    for rp in sorted(results.glob("*/replay.json")):
        r = json.loads(rp.read_text())
        key = r["inputs"]["service_time_exp"]
        if key not in newest or r.get("created_utc", "") > newest[key][1].get("created_utc", ""):
            newest[key] = (rp, r)
    out: dict[tuple[str, str], list[dict]] = {}
    for svc_name, (rp, r) in sorted(newest.items()):
        svc = results / svc_name
        rds = aggregate.run_dirs(svc) if svc.is_dir() else []
        if not rds:
            continue
        meta = json.loads((rds[0] / "meta.json").read_text())
        tiers = replay_tiers(r)
        by_rate = {}
        for t in tiers.values():
            for p in t.get("per_rate") or []:
                by_rate[p["rate_rps"]] = p  # replayed P95 at a rate does not depend on the tier being searched
        pts = [{"users": 10 * q, "rate_rps": q, "ttft_p95_s": p["ttft_p95_s"], "tpot_p95_s": p["tpot_p95_s"]}
               for q, p in sorted(by_rate.items())]
        caps = [{"tier": name, "capacity_users": t["capacity"]["capacity_users"],
                 "label": t.get("label", "trace-replay"), "reportable": t.get("reportable", t.get("validated")),
                 "validated": t.get("validated", t.get("reportable"))}
                for name, t in tiers.items() if t.get("capacity")]
        out.setdefault((meta["platform"], group_model(meta["models"])), []).append(
            {"exp_id": rp.parent.name, "points": pts, "capacities": caps, "phase": meta["config"].get("phase"),
             "config": config_label(meta["config"]["backend"]),
             # pre-v1.4 callers: the strict tier's capacity
             "capacity_users": next((c["capacity_users"] for c in caps if c["tier"] == "strict"), None),
             "label": next((c["label"] for c in caps if c["tier"] == "strict"), "trace-replay"),
             "reportable": next((c["reportable"] for c in caps if c["tier"] == "strict"), False)})
    return out


def f2_groups(results: Path) -> dict[tuple[str, str], list[dict]]:
    """(platform, model) -> one aggregate per *series* and GPU card: experiments sharing a ``series`` label (one
    experiment per rate) are merged into one curve, unless they ran on different cards (then one curve per card);
    without a label the series is the exp_id."""
    groups: dict[tuple[str, str], dict[tuple[str, str | None], dict]] = {}
    for exp in _experiments(results):
        if _profiled(exp):
            continue
        agg = aggregate.aggregate_experiment(exp)
        # service-time (back_to_back) runs have no arrival rate and are never load points (ARCH 4)
        agg["points"] = [p for p in agg["points"] if p["offered_rps"] is not None]
        if not agg["points"]:
            continue
        meta0 = json.loads((aggregate.run_dirs(exp)[0] / "meta.json").read_text())
        agg["slo"] = meta0["config"].get("slo")
        agg["config"] = run_config_label(meta0["config"])
        agg["phase"] = meta0["config"].get("phase")
        cards = {run_card(results, rd) for rd in aggregate.run_dirs(exp)}
        card = _card_label(cards.pop()) if len(cards) == 1 else "mixed"
        p0 = agg["points"][0]
        by_series = groups.setdefault((p0["platform"], group_model(meta0["models"])), {})
        key = (agg["series"], card)
        if key in by_series:
            merged = by_series[key]
            merged["points"] = sorted(merged["points"] + agg["points"], key=lambda p: p["offered_rps"])
            merged["exp_ids"].append(agg["exp_id"])
            if "sweep" in agg:
                merged["sweep"] = agg["sweep"]
        else:
            by_series[key] = {**agg, "exp_id": agg["series"], "exp_ids": [agg["exp_id"]], "card": card}
    out = {}
    for g, by_series in groups.items():
        n_cards: dict[str, int] = {}
        for series, _ in by_series:
            n_cards[series] = n_cards.get(series, 0) + 1
        # a figure that holds runs from several cards names the card of every curve (SPEC 7.2 disclosure)
        multi = len({c for _, c in by_series if c is not None}) > 1
        for (series, card), agg in by_series.items():
            # legend label: the experiments the curve holds (the series name is only the merge key)
            agg["label"] = ", ".join(agg["exp_ids"])
            if n_cards[series] > 1:
                agg["exp_id"] = f"{series} [card {card}]"
            if n_cards[series] > 1 or (multi and card is not None):
                agg["label"] += f" [card {card}]"
        out[g] = list(by_series.values())
    return out


def plot_f2(aggs: list[dict], title: str, out: Path, slo: metrics.Slo = metrics.TEXT_SLO,
            replays: list[dict] | None = None, relaxed: metrics.Slo | None = None) -> Path:
    import os

    # Figures are files, so the backend is always Agg. Notebooks (Kaggle) export MPLBACKEND pointing at an inline
    # backend that a clean venv does not have, and matplotlib rejects it on import; override it before importing.
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.8})
    from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

    colors = config_colors([a.get("config", a["exp_id"]) for a in aggs]
                           + [r.get("config", r["exp_id"]) for r in replays or []])
    style, seen = [], {}
    for a in aggs:  # colour = configuration, marker = which series of that configuration
        cfg = a.get("config", a["exp_id"])
        style.append((colors[cfg], MARKERS[seen.get(cfg, 0) % len(MARKERS)]))
        seen[cfg] = seen.get(cfg, 0) + 1
    n_leg = len(aggs) + len(replays or [])
    # legend height: entries in 2 columns, each as many lines as its wrapped label (an estimate before plotting)
    est = [len(wrap_label(a.get("label", a["exp_id"]) + " : strict capacity 999 users", 72).split("\n")) for a in aggs]
    est += [2] * len(replays or [])
    leg_rows = (sum(est) + 1) // 2 if n_leg > 1 else 0
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2 + 0.22 * leg_rows), facecolor=SURFACE, sharex=True)
    panels = [("ttft_p95_s", "P95 TTFT (s)", slo.ttft_p95_max_s), ("tpot_p95_s", "P95 TPOT (s)", slo.tpot_p95_max_s)]
    for ax, (key, label, bound) in zip(axes, panels, strict=True):
        ax.set_facecolor(SURFACE)
        for k, agg in enumerate(aggs):
            pts = [p for p in agg["points"] if p[key]["median"] is not None]
            if not pts:
                continue
            c, mk = style[k]
            xs = [p["users"] for p in pts]
            med = [p[key]["median"] for p in pts]
            lo = [p[key]["median"] - p[key]["min"] for p in pts]
            hi = [p[key]["max"] - p[key]["median"] for p in pts]
            cap = agg.get("sweep", {}).get("capacity_users")
            tier_name = (agg.get("sweep") or {}).get("tier") or "strict"
            name = agg.get("label", agg["exp_id"]) + (f": {tier_name} capacity {cap:g} users" if cap else "")
            ax.plot(xs, med, color=c, lw=2, zorder=2, label=name, marker=mk, markersize=0)
            ax.errorbar(xs, med, yerr=[lo, hi], fmt="none", ecolor=c, elinewidth=1.2, capsize=3, zorder=2)
            full = [p["n_valid"] >= 3 for p in pts]
            ax.scatter([x for x, f in zip(xs, full, strict=True) if f],
                       [m for m, f in zip(med, full, strict=True) if f],
                       s=44, color=c, edgecolor=SURFACE, linewidth=1, zorder=3, marker=mk)
            ax.scatter([x for x, f in zip(xs, full, strict=True) if not f],
                       [m for m, f in zip(med, full, strict=True) if not f],
                       s=44, facecolor=SURFACE, edgecolor=c, linewidth=1.6, zorder=3, marker=mk)
            if cap and key == "ttft_p95_s":  # capacity: a dotted line here, the number in the legend
                ax.axvline(cap, color=c, lw=1, ls=":", zorder=1)
            # saturated points stopped early (SPEC 7.3) have no percentile: TTFT is only known to exceed the stop
            # bound, so they are drawn as censored "at least" markers on the TTFT panel
            cens = [p for p in agg["points"] if p.get("all_valid_early_stopped") and p[key]["median"] is None]
            if cens and key == "ttft_p95_s":
                ax.scatter([p["users"] for p in cens], [p["early_stop_ttft_s"] for p in cens], marker="^", s=60,
                           facecolor=SURFACE, edgecolor=c, linewidth=1.6, zorder=3)
                for p in cens:
                    xy = (p["users"], p["early_stop_ttft_s"])
                    ax.annotate("", xy=(xy[0], xy[1] * 3), xytext=xy, zorder=2,
                                arrowprops={"arrowstyle": "->", "color": c, "lw": 1.2})
                    ax.annotate(f"saturated:\n> {xy[1]:g} s, unbounded", xy, xytext=(6, -14),
                                textcoords="offset points", ha="left", fontsize=7.5, color=INK2)
        for rp in replays or []:
            c = colors[rp.get("config", rp["exp_id"])]
            pts = [p for p in rp["points"] if p[key] is not None]
            caps = rp.get("capacities") or [{"tier": "strict", "capacity_users": rp["capacity_users"],
                                             "label": rp["label"], "reportable": rp.get("reportable", True)}]
            caps = sorted(caps, key=lambda cp: cp["capacity_users"])
            what = "; ".join(f"{cp['tier']} {cp['capacity_users']:.3g} users"
                             + ("" if cp.get("validated", cp.get("reportable", True))
                                else f" ({replay_tag(cp).replace('trace replay, ', '')})") for cp in caps)
            ax.plot([p["users"] for p in pts], [p[key] for p in pts], color=c, lw=1.4, ls=(0, (5, 3)), zorder=2,
                    marker="D", markersize=5, markerfacecolor=SURFACE, markeredgecolor=c, markeredgewidth=1.4,
                    label=f"{rp['exp_id']} (trace replay; capacity {what})")
            if key == "ttft_p95_s":  # capacities: dotted lines here, the numbers in the legend
                for cp in caps:
                    ax.axvline(cp["capacity_users"], color=c, lw=1, ls=":", zorder=1)
        rbound = None if relaxed is None else {"ttft_p95_s": relaxed.ttft_p95_max_s,
                                               "tpot_p95_s": relaxed.tpot_p95_max_s}[key]
        both = rbound is not None and rbound == bound
        ax.axhline(bound, color=SLO_INK, lw=1.2, ls="--", zorder=1)
        name = "SLO" if relaxed is None or both else "strict SLO"
        ax.annotate(f"{name} {bound:g} s" + (" (both tiers)" if both else ""),
                    xy=(0.01, bound), xycoords=("axes fraction", "data"), xytext=(2, 3), textcoords="offset points",
                    fontsize=8, color=INK2)
        if rbound is not None and not both:
            ax.axhline(rbound, color=SLO_INK, lw=1.2, ls=(0, (1, 2)), zorder=1)
            ax.annotate(f"relaxed SLO {rbound:g} s", xy=(0.01, rbound), xycoords=("axes fraction", "data"),
                        xytext=(2, 3), textcoords="offset points", fontsize=8, color=INK2)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        lo_y, hi_y = ax.get_ylim()
        if hi_y / lo_y < 10:  # less than a decade visible: label the 2x and 5x ticks too
            ax.yaxis.set_minor_locator(LogLocator(subs=(2.0, 5.0)))
            ax.yaxis.set_minor_formatter(FormatStrFormatter("%g"))
        else:
            ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("offered load (users; λ = users / 10 s)")
        ax.set_ylabel(label)
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        sec = ax.secondary_xaxis("top", functions=(lambda u: u / 10, lambda r: r * 10))
        sec.set_xlabel("λ (req/s)", color=INK2)
    from matplotlib.lines import Line2D

    handles, labels = axes[0].get_legend_handles_labels()
    labels = [wrap_label(x, 72) for x in labels]
    # the series lines carry their marker at size 0 (the points are drawn by scatter): show it in the legend
    handles = [Line2D([], [], color=h.get_color(), lw=h.get_linewidth(), ls=h.get_linestyle(), marker=h.get_marker(),
                      markersize=6 if h.get_markersize() == 0 else h.get_markersize(),
                      markerfacecolor=h.get_markerfacecolor(), markeredgecolor=h.get_markeredgecolor())
               for h in handles]
    if len(handles) == 1:
        title += f"\nexperiment {labels[0]}"
    elif handles:  # a legend only for >= 2 series
        fig.legend(handles, labels, loc="lower center", ncol=min(2, len(labels)), frameon=False,
                   bbox_to_anchor=(0.5, 0.0), fontsize=8)
    fig.suptitle(title, fontsize=10, color=INK)
    note = ("median over valid repeats; bars = min–max; hollow marker = < 3 valid runs; "
            "▲↑ = saturated, stopped early: TTFT only known to exceed the stop bound")
    if replays:
        note += "\n◇ dashed = trace replay (SPEC 7.5): computed from measured service times, not a load run"
    if relaxed is not None:
        note += (f"\nstrict tier (headline): P95 TTFT ≤ {slo.ttft_p95_max_s:g} s; relaxed tier (SPEC 5.3 v1.4): "
                 f"≤ {relaxed.ttft_p95_max_s:g} s; TPOT ≤ {slo.tpot_p95_max_s:g} s in both")
    if any("[card " in a.get("label", a["exp_id"]) for a in aggs):
        note += "\n[card …] = the physical GPU (UUID prefix): Kaggle T4 cards differ in speed, so curves are split"
    n_lines = note.count("\n") + 1
    h = fig.get_figheight()
    leg_h = (0.24 * leg_rows + 0.05) / h  # legend rows at the bottom, the footnote above them
    fig.text(0.5, leg_h, note, ha="center", va="bottom", fontsize=7.5, color=INK2, linespacing=1.4)
    fig.tight_layout(rect=(0, leg_h + (0.17 * n_lines + 0.12) / h, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


# --- F1: batch-size lever vs roofline (P4-AC2, H2) ------------------------------------------------------------------

def f1_table(results: Path, run_dir: Path) -> dict:
    """Measured decode step vs roofline prediction per batch size, for one ``llmserve batchbench`` run.

    Context per B = padded prompt length + half the all-rows-active steps (the median step of ``step_full``).
    Predictions (labelled as such): the roofline lower bound with the **same card's** roofs (``roofline.roofs_for``),
    and "roofline + fixed overhead": the B = 1 gap between measurement and roofline (launch / Python / sampling
    cost per step, assumed independent of B) added to every B. None when there are no same-card roofs."""
    from llmserve.analysis import roofline

    bb = json.loads((run_dir / "batchbench.json").read_text())
    roofs, how = roofline.roofs_for(results, run_dir)
    m = {"weight_bytes": bb.get("weight_bytes"), "n_params": bb.get("n_params"),
         "kv_bytes_per_token": bb.get("kv_bytes_per_token")}
    can_predict = roofs is not None and all(v for v in m.values())
    rows = []
    for p in bb["points"]:
        if p["oom"]:
            continue
        ctx = p["prompt_max"] + (p["full_steps"] + 1) / 2
        row = {"batch_size": p["batch_size"], "ctx": ctx, "step_full_ms": p["step_full_ms"],
               "decode_tok_s": p["decode_tok_s"], "useful_tok_s": p["useful_tok_s"],
               "computed_tok_s": p["computed_tok_s"], "waste_frac": p["waste_frac"],
               "peak_mem_mb": p["peak_mem_mb"]}
        if can_predict:
            pr = roofline.decode_step(p["batch_size"], ctx, **m, roofs=roofs)
            row.update(pred_mem_ms=1e3 * pr["mem_s"], pred_compute_ms=1e3 * pr["compute_s"],
                       pred_roof_ms=1e3 * pr["t_s"], pred_bound=pr["bound"])
        rows.append(row)
    overhead_ms = None
    if can_predict and rows and rows[0]["batch_size"] == 1 and rows[0]["step_full_ms"]["median"]:
        overhead_ms = rows[0]["step_full_ms"]["median"] - rows[0]["pred_roof_ms"]
        for r in rows:
            r["pred_roof_plus_overhead_ms"] = r["pred_roof_ms"] + overhead_ms
    return {"run_id": bb["run_id"], "exp_id": bb["exp_id"], "model": bb["model"], "device": bb["device"],
            "oom_at": bb.get("oom_at"), "roofs": None if roofs is None else roofs.__dict__, "roofs_match": how,
            "crossover_batch": (roofline.crossover_batch(rows[-1]["ctx"], **m, roofs=roofs)
                                if can_predict and rows else None),
            "overhead_ms": overhead_ms, "rows": rows, "prediction_note": "pred_* values are roofline predictions"}


def plot_f1(t: dict, title: str, out: Path) -> Path:
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), facecolor=SURFACE)
    rows = [r for r in t["rows"] if r["step_full_ms"]["median"] is not None]
    bs = [r["batch_size"] for r in rows]
    pred = "pred_roof_ms" in (rows[0] if rows else {})

    def meas(ax, key, c, label, scale=1.0):
        med = [r[key]["median"] * scale for r in rows]
        lo = [(r[key]["median"] - r[key]["min"]) * scale for r in rows]
        hi = [(r[key]["max"] - r[key]["median"]) * scale for r in rows]
        ax.plot(bs, med, color=c, lw=2, zorder=3, label=label)
        ax.errorbar(bs, med, yerr=[lo, hi], fmt="none", ecolor=c, elinewidth=1.2, capsize=3, zorder=3)
        ax.scatter(bs, med, s=40, color=c, edgecolor=SURFACE, linewidth=1, zorder=4)

    ax = axes[0]
    meas(ax, "step_full_ms", SERIES[0], "measured: decode step, all rows active")
    if pred:
        ax.plot(bs, [r["pred_roof_ms"] for r in rows], color=INK2, lw=1.4, zorder=2,
                label="prediction: roofline lower bound max(bytes/BW, FLOPs/F)")
        ax.plot(bs, [r["pred_compute_ms"] for r in rows], color=INK2, lw=1, ls=":", zorder=2,
                label="prediction: compute term only (FLOPs / large-matmul F)")
        if "pred_roof_plus_overhead_ms" in rows[0]:
            ax.plot(bs, [r["pred_roof_plus_overhead_ms"] for r in rows], color=SERIES[1], lw=1.4, ls=(0, (5, 3)),
                    zorder=2, label=f"prediction: roofline + B=1 overhead ({t['overhead_ms']:.1f} ms/step)")
    ax.set_ylabel("decode step time (ms)")
    ax.set_yscale("log")
    ax = axes[1]
    meas(ax, "decode_tok_s", SERIES[0], "measured: B / step (computed tokens/s)")
    meas(ax, "useful_tok_s", SERIES[2], "measured: useful output tokens/s (whole batch, incl. prefill)")
    if pred:
        ax.plot(bs, [b * 1e3 / r["pred_roof_ms"] for b, r in zip(bs, rows, strict=True)], color=INK2, lw=1.4,
                zorder=2, label="prediction: B / roofline step")
        if "pred_roof_plus_overhead_ms" in rows[0]:
            ax.plot(bs, [b * 1e3 / r["pred_roof_plus_overhead_ms"] for b, r in zip(bs, rows, strict=True)],
                    color=SERIES[1], lw=1.4, ls=(0, (5, 3)), zorder=2, label="prediction: B / (roofline + overhead)")
    ax.set_ylabel("tokens/s")
    ax.set_yscale("log")
    from matplotlib.ticker import FormatStrFormatter, NullFormatter

    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.set_xscale("log", base=2)
        ax.set_xticks(bs)
        ax.xaxis.set_major_formatter(FormatStrFormatter("%d"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.set_xlabel("batch size B")
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if t.get("oom_at"):
            ax.annotate(f"OOM at B={t['oom_at']}", xy=(0.99, 0.02), xycoords="axes fraction", ha="right",
                        fontsize=8, color=INK2)
        ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.suptitle(f"{title}\nrun {t['exp_id']}/{t['run_id']}", fontsize=10, color=INK)
    if pred:
        r = t["roofs"]
        note = (f"roofs: copy {r['bw_gbps']:.1f} GB/s, large-matmul FP16 (8192³) {r['tflops_sustained']:.1f} TFLOP/s "
                f"({t['roofs_match']}); context = padded prompt + median active step; median over 3 repeats, "
                "bars = min–max")
    else:
        note = f"no roofline prediction: {t['roofs_match']}; median over 3 repeats, bars = min–max"
    import textwrap

    fig.text(0.5, 0.01, textwrap.fill(note, 150), ha="center", va="bottom", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    return _save(fig, out)


def f1_runs(results: Path) -> list[Path]:
    return sorted(p.parent for p in results.glob("*/*/batchbench.json"))


# --- F3: capacity per configuration, strict and relaxed (SPEC 9.3 v1.4) --------------------------------------------

def config_label(backend: dict) -> str:
    """A configuration's name from its backend config: the engine, plus the batching policy when there is one."""
    if backend["name"] == "vllm":  # P5: the three things that differ between vLLM configurations
        weights = {"awq": "INT4-AWQ", "gptq": "INT4-GPTQ"}.get(backend.get("quantization"), "FP16")
        cache = "on" if backend.get("enable_prefix_caching") else "off"
        eager = ", eager ablation" if backend.get("enforce_eager") else ""
        chunk = ""
        if backend.get("enable_chunked_prefill"):
            budget = backend.get("max_num_batched_tokens")
            chunk = ", chunked prefill" + (f" {budget}" if budget else "")
        gmu = backend.get("gpu_memory_utilization")
        gmu = f", gmu {gmu:g}" if gmu is not None and abs(gmu - 0.9) > 1e-9 else ""  # P6 co-location: 0.70
        return f"vllm {weights} (prefix cache {cache}{chunk}{gmu}{eager})"
    pol = backend.get("policy")
    if not pol:
        return backend["name"]
    if pol["kind"] == "static":
        return f"{backend['name']} static(B={pol['batch_size']}, timeout {pol['timeout_ms']:g} ms)"
    return f"{backend['name']} dynamic(max {pol['max_batch']}, wait {pol['max_wait_ms']:g} ms)"


def run_config_label(cfg: dict) -> str:
    """config_label of a run's resolved config, plus the ASR batching policy for speech runs (P6)."""
    label = config_label(cfg["backend"])
    b = ((cfg.get("speech") or {}).get("asr_config") or {}).get("batching")
    if not b:
        return label
    if b.get("kind") == "none":
        return f"{label} + ASR batch 1"
    return f"{label} + ASR {b['kind']}({b.get('max_batch')}, {b.get('max_wait_ms', 0):g} ms)"


def _median(xs: list[float]) -> float | None:
    import statistics

    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def runs_busy_clock(results: Path, exp: str, run_ids: list[str] | None = None) -> float | None:
    """Median over runs of the telemetry's mean SM clock during the measured window (``summary.json → gpu →
    sm_clock_mean_mhz``): the card's busy clock under that load (SPEC 7.2 v1.7 names every capacity's card and
    clock; sessions before v1.7 have no SPEC 8.4 sustained test, so this is the clock they have)."""
    rds = aggregate.run_dirs(results / exp)
    if run_ids is not None:
        rds = [rd for rd in rds if rd.name in set(run_ids)]
    return _median([(json.loads((rd / "summary.json").read_text()).get("gpu") or {}).get("sm_clock_mean_mhz")
                    for rd in rds])


def exp_card_clock(results: Path, exp: str) -> tuple[str | None, float | None]:
    """(card label, busy clock) of an experiment's runs: its single card (None if several or unknown) and the median
    of their mean SM clocks. Used for replay rows, whose card is their service-time runs' card."""
    rds = aggregate.run_dirs(results / exp)
    cards = {run_card(results, rd) for rd in rds}
    card = _card_label(next(iter(cards))) if len(cards) == 1 else None
    return card, runs_busy_clock(results, exp)


def sweep_busy_clock(results: Path, exp: str, file: str = "sweep.json") -> float | None:
    """Busy clock at a sweep's capacity point (the runs that set the capacity); None for an open bracket."""
    sw = json.loads((results / exp / file).read_text())
    pt = next((p for p in sw.get("points") or [] if p["rate_rps"] == sw.get("capacity_rps")), None)
    if sw.get("capacity_rps") is None or pt is None:
        return None
    return runs_busy_clock(results, exp, pt["run_ids"])


def _point_clock(results: Path, exp: str, file: str, rate: float | None) -> float | None:
    """Busy clock of a sweep's runs at one rate (an open bracket's failing upper point)."""
    sw = json.loads((results / exp / file).read_text())
    pt = next((p for p in sw.get("points") or [] if p["rate_rps"] == rate), None)
    return runs_busy_clock(results, exp, pt["run_ids"]) if pt else None


P5_PROTOCOL = "v1.5 protocol (≈ 12–45 s windows)"  # P6-AC0(c): the label of the P5 values shown alongside


def f3_groups(results: Path) -> dict[tuple[str, str], dict[str, dict]]:
    """(platform, model) -> configuration -> tier -> capacity entry. An entry has ``kind`` (sweep | replay |
    censored), ``users`` (capacity, None when censored), ``upper_users`` (censored only), ``reportable`` and
    ``source`` (exp_id). Sources: real sweeps (``sweep.json``, its tier; ``sweep-relaxed.json``), censored strict
    tests, and trace replays (``replay.json``, per tier; a replay that is not validated is drawn as such). A sweep
    that ended with an open bracket [None, hi] (P6 ``p6b-speech-sweep-dyn8``) is an upper bound, labelled
    unresolved.

    Row names (SPEC 7.2 v1.7): every measured row names its card and the card's busy SM clock at the capacity point
    (``sweep_busy_clock``); P5's sweeps (pre-v1.6 windows) also carry ``P5_PROTOCOL``. Rows never merge cards, and
    speech runs form their own group (``group_model``)."""
    out: dict[tuple[str, str], dict[tuple, dict]] = {}

    def put(group, key, tier, entry):
        cur = out.setdefault(group, {}).setdefault(key, {})
        old = cur.get(tier)
        # a real sweep beats a replay of the same configuration and tier
        if old is None or (old["kind"] == "replay" and entry["kind"] != "replay"):
            cur[tier] = entry

    for exp in _experiments(results):
        sw = exp / "sweep.json"
        if not sw.exists() or _profiled(exp):
            continue
        meta = json.loads((aggregate.run_dirs(exp)[0] / "meta.json").read_text())
        group, cfg = (meta["platform"], group_model(meta["models"])), run_config_label(meta["config"])
        cards = {run_card(results, rd) for rd in aggregate.run_dirs(exp)}
        card = _card_label(cards.pop()) if len(cards) == 1 else "mixed"
        sweep_cfg = json.loads(sw.read_text()).get("sweep") or {}
        tag = P5_PROTOCOL if meta["config"].get("phase") == 5 and not sweep_cfg.get("window_s") else None
        key = (cfg, card, tag)
        agg = aggregate.aggregate_experiment(exp)
        if "censored_strict" in agg:
            c = agg["censored_strict"]
            if c.get("censored"):
                put(group, key, "strict", {"kind": "censored", "users": None, "upper_users": 10 * c["rate_rps"],
                                           "label": c["label"], "reportable": True, "source": exp.name,
                                           "clock_mhz": runs_busy_clock(results, exp.name)})
            continue
        for k, file in (("sweep", "sweep.json"), ("sweep_relaxed", "sweep-relaxed.json")):
            sw_ = agg.get(k) or {}
            bu = sw_.get("bracket_users") or [None, None]
            if sw_.get("capacity_users") is not None:
                put(group, key, sw_["tier"], {"kind": "sweep", "users": sw_["capacity_users"], "upper_users": None,
                                              "label": f"sweep, bracket {sw_['bracket_users']}",
                                              "reportable": True, "source": exp.name,
                                              "clock_mhz": sweep_busy_clock(results, exp.name, file)})
            elif sw_ and bu[0] is None and bu[1] is not None:
                put(group, key, sw_["tier"], {
                    "kind": "censored", "users": None, "upper_users": bu[1],
                    "label": f"unresolved: < {bu[1]:g} users (no confirmed passing λ; sweep note: {sw_.get('note')})",
                    "reportable": True, "source": exp.name,
                    "clock_mhz": _point_clock(results, exp.name, file, (sw_.get("bracket_rps") or [None, None])[1])})
    reps = f2_replays(results)
    for group, rps in reps.items():
        for rp in rps:
            svc = results / json.loads((results / rp["exp_id"] / "replay.json").read_text())["inputs"][
                "service_time_exp"]
            meta = json.loads((aggregate.run_dirs(svc)[0] / "meta.json").read_text())
            card, clk = exp_card_clock(results, svc.name)
            key = (run_config_label(meta["config"]), card, None)
            for c in rp["capacities"]:
                put(group, key, c["tier"], {"kind": "replay", "users": c["capacity_users"], "upper_users": None,
                                            "label": c["label"], "reportable": bool(c["reportable"]),
                                            "validated": bool(c.get("validated", c["reportable"])),
                                            "source": rp["exp_id"], "clock_mhz": clk})
    named: dict[tuple[str, str], dict[str, dict]] = {}
    for group, cfgs in out.items():
        for (cfg, card, tag), tiers in cfgs.items():
            clk = next((tiers[t]["clock_mhz"] for t in ("strict", "relaxed")
                        if tiers.get(t) and tiers[t].get("clock_mhz") is not None), None)
            parts = [f"card {card}" + (f", {clk:.0f} MHz" if clk is not None else "")] if card else []
            label = "; ".join(parts + ([tag] if tag else []))
            named.setdefault(group, {})[f"{cfg} [{label}]" if label else cfg] = tiers
    return named


def f3_tiers(model: str) -> tuple[tuple[str, str], ...]:
    """(tier, panel title) pairs of an F3 group: speech mode keeps only the speech SLO (SPEC 5.3)."""
    if model.endswith("(speech)"):
        return (("strict", "speech SLO"),)
    return (("strict", "strict SLO (headline)"), ("relaxed", "relaxed SLO"))


def plot_f3(cfgs: dict[str, dict], title: str, out: Path,
            tiers: tuple[tuple[str, str], ...] = (("strict", "strict SLO (headline)"), ("relaxed", "relaxed SLO"))
            ) -> Path:
    plt = _mpl()
    names = list(cfgs)
    colors = config_colors(names)
    labels = [wrap_label(n, 58) for n in names]
    rows_h = sum(0.22 * (lab.count("\n") + 1) + 0.25 for lab in labels)
    fig, axes = plt.subplots(1, len(tiers), figsize=(7 + 5.5 * len(tiers), 1.9 + rows_h), facecolor=SURFACE,
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (tier, panel) in zip(axes, tiers, strict=True):
        ax.set_facecolor(SURFACE)
        vals = [cfgs[n].get(tier) for n in names]
        top = max([v["users"] or v["upper_users"] or 0 for v in vals if v] + [1.0])
        for y, v in enumerate(vals):
            c = colors[names[y]]
            if v is None:
                ax.annotate("not measured", xy=(0, y), xytext=(4, 0), textcoords="offset points", va="center",
                            fontsize=8, color=INK2)
                continue
            if v["kind"] == "censored":
                ax.scatter([v["upper_users"]], [y], marker="<", s=70, color=c, zorder=3)
                why = "unresolved" if "unresolved" in str(v.get("label")) else "censored"
                ax.annotate(f"< {v['upper_users']:g} users ({why})", xy=(v["upper_users"], y), xytext=(8, 0),
                            textcoords="offset points", va="center", fontsize=8, color=INK)
                continue
            replay = v["kind"] == "replay"
            ax.barh(y, v["users"], height=0.55, color=SURFACE if replay else c, edgecolor=c, linewidth=1.4,
                    hatch="///" if replay else None, alpha=1.0 if v.get("validated", True) else 0.45, zorder=2)
            tag = replay_tag(v) if replay else "sweep"
            ax.annotate(f"{v['users']:.3g} users ({tag})", xy=(v["users"], y), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8, color=INK)
        ax.set_xlim(0, top * 2.0)
        ax.set_title(panel, fontsize=9, color=INK)
        ax.set_xlabel("capacity (users per GPU at the SLO; users = 10 s × λ)")
        ax.grid(True, axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels(labels, fontsize=7.5)
    axes[0].invert_yaxis()
    fig.suptitle(title, fontsize=10, color=INK)
    fig.text(0.5, 0.01, "solid = real capacity sweep (SPEC 7.3); hatched = trace replay (SPEC 7.5), faded if not "
             "validated (SPEC 7.5 outcomes); ◀ = censored or unresolved: capacity is below the marked value;\n"
             "[card, MHz] = the card and its mean SM clock over the measured window at the capacity point "
             "(service-time runs for a replay)",
             ha="center", va="bottom", fontsize=7.5, color=INK2)
    w = fig.get_size_inches()[0]
    longest = max(len(x) for lab in labels for x in lab.split("\n"))
    left = min(0.5, (0.3 + 0.062 * longest) / w)  # room for the wrapped row names (~0.062 in per char at 7.5 pt)
    fig.subplots_adjust(left=left, right=0.97, top=1 - 0.75 / fig.get_size_inches()[1],
                        bottom=0.9 / fig.get_size_inches()[1], wspace=0.08)
    return _save(fig, out)


# --- F4: GPU memory breakdown, FP16 vs INT4 (P5-AC4, SPEC 9.3) -----------------------------------------------------

IDLE_NVML_MB = 448  # NVML "used" on an idle T4 (P2 Kaggle smoke test); subtracted from NVML peaks


def f4_table(results: Path, exps: list[str]) -> dict:
    """Per experiment (first run's server log; the split is identical across repeats): vLLM's own memory budget split
    (weights, KV cache, other = budget − weights − KV: activation peak, non-torch memory, rounding of vLLM's log) and,
    as an independent check, the NVML peak on the backend's GPU minus the idle T4's NVML 'used' (median over runs)."""
    import csv
    import statistics

    rows = []
    for exp in exps:
        rds = aggregate.run_dirs(results / exp)
        s = json.loads((rds[0] / "summary.json").read_text())
        meta = json.loads((rds[0] / "meta.json").read_text())
        mg, fa = s["backend"]["server_log"]["memory_gib"], s["backend"]["server_facts"]
        peaks = []
        for rd in rds:
            dev = str(json.loads((rd / "meta.json").read_text())["hardware"]["backend_gpu"]["index"])
            with open(rd / "gpu.csv") as fh:
                vals = [float(r["mem_used_mb"]) for r in csv.DictReader(fh) if r["device"] == dev and r["mem_used_mb"]]
            if vals:
                peaks.append(max(vals))
        rows.append({"exp_id": exp, "run_ids": [rd.name for rd in rds],
                     "config": config_label(meta["config"]["backend"]),
                     "card": _card_label(run_card(results, rds[0])),
                     "total_gib": mg["total_gpu"], "budget_gib": mg["budget"], "weights_gib": mg["weights"],
                     "kv_gib": mg["kv_cache"], "other_gib": mg["budget"] - mg["weights"] - mg["kv_cache"],
                     "activation_peak_gib": mg["activation_peak"], "non_torch_gib": mg["non_torch"],
                     "gpu_blocks": fa["gpu_blocks"], "kv_tokens": fa["kv_capacity_tokens"],
                     "nvml_peak_gib": (statistics.median(peaks) - IDLE_NVML_MB) / 1024 if peaks else None})
    return {"rows": rows, "idle_nvml_mb": IDLE_NVML_MB}


def plot_f4(t: dict, out: Path) -> Path:
    plt = _mpl()
    rows = t["rows"]
    fig, ax = plt.subplots(figsize=(10, 1.9 + 0.75 * len(rows)), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    parts = [("weights_gib", "weights", SERIES[0]), ("kv_gib", "KV cache", SERIES[2]),
             ("other_gib", "other (activations, non-torch)", SERIES[3])]
    for y, r in enumerate(rows):
        left = 0.0
        for key, name, c in parts:
            ax.barh(y, r[key], left=left, height=0.55, color=c, edgecolor=SURFACE, label=name if y == 0 else None)
            if r[key] > 0.6:
                extra = f"\n{r['kv_tokens']:,} tokens" if key == "kv_gib" else ""
                ax.text(left + r[key] / 2, y, f"{r[key]:.2f} GiB{extra}", ha="center", va="center", fontsize=8,
                        color="white")
            left += r[key]
        ax.barh(y, r["total_gib"] - r["budget_gib"], left=r["budget_gib"], height=0.55, color=SURFACE,
                edgecolor=GRID, hatch="..", label="outside vLLM's budget" if y == 0 else None)
        if r["nvml_peak_gib"] is not None:
            ax.plot([r["nvml_peak_gib"]] * 2, [y - 0.36, y + 0.36], color=INK, lw=1.6,
                    label=f"NVML peak − idle {t['idle_nvml_mb']} MB" if y == 0 else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['config']}\n{r['exp_id']} [card {r['card']}]" for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("GPU memory (GiB)")
    ax.set_xlim(0, max(r["total_gib"] for r in rows) * 1.02)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=5)
    fig.suptitle("F4 GPU memory: FP16 vs INT4 weights, same vLLM budget (gpu_memory_utilization 0.9)", fontsize=10,
                 color=INK)
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    return _save(fig, out)


# --- F5: waterfall baseline → O1 → O2 → +prefix → +INT4 (P5-AC5, SPEC 9.3) -----------------------------------------

def _src_card(results: Path, exp: str) -> str | None:
    d = results / exp
    rp = d / "replay.json"
    if rp.exists():  # a replay's card is its service-time runs' card
        d = results / json.loads(rp.read_text())["inputs"]["service_time_exp"]
    rds = aggregate.run_dirs(d)
    return _card_label(run_card(results, rds[0])) if rds else None


def _resolve_value(results: Path, src: dict) -> dict:
    kind, exp = src["kind"], src["exp"]
    if kind in ("replay", "replay_range"):
        r = json.loads((results / exp / "replay.json").read_text())
        tier = r["tiers"][src["tier"]] if r.get("tiers") else {**r, **replay_tiers(r)["strict"]}  # v1.3: strict only
        users = tier["capacity"]["capacity_users"]
        if kind == "replay":
            return {"users": users, "how": "trace replay"}
        caps = [tier[k]["capacity_users"] for k in ("capacity", "capacity_uncalibrated", "capacity_b_factors",
                                                    "capacity_b_overall") if tier.get(k)]
        return {"users": users, "lo": min(caps), "hi": max(caps), "how": "trace replay, range (iii)+(iv)"}
    sw = json.loads((results / exp / src.get("file", "sweep.json")).read_text())
    if kind == "censored":
        return {"upper": sw["upper_bound_users"], "how": "censored"}
    if kind == "sweep":
        return {"users": sw["capacity_users"], "how": f"sweep, bracket {sw['bracket_users']}"}
    raise ValueError(f"unknown F5 source kind {kind!r}")


def _resolve_tok(results: Path, src: dict) -> tuple[float, str]:
    if src["kind"] == "sweep_tok":  # measured: median output tokens/s of the runs at the capacity point
        sw = json.loads((results / src["exp"] / src.get("file", "sweep.json")).read_text())
        pt = next(p for p in sw["points"] if p["rate_rps"] == sw["capacity_rps"])
        vals = [json.loads((results / src["exp"] / rid / "summary.json").read_text())["output_tokens_per_s"]
                for rid in pt["run_ids"]]
        return float(sorted(vals)[len(vals) // 2]), "measured at capacity"
    if src["kind"] == "replay_tok":  # derived: capacity λ × the reference mean n_out (no load run at capacity)
        tier = json.loads((results / src["exp"] / "replay.json").read_text())["tiers"][src["tier"]]
        ref = json.loads((results / src["ref_run"] / "summary.json").read_text())
        return tier["capacity"]["capacity_rps"] * ref["output_len"]["mean"], "derived: λ × reference n_out"
    raise ValueError(f"unknown F5 tokens/s source {src['kind']!r}")


def _src_clock(results: Path, src: dict) -> float | None:
    """Busy SM clock behind an F5 value (SPEC 7.2 v1.7): a sweep's capacity-point runs, a censored test's runs, a
    replay's service-time runs (batch-1 load: the baseline is memory-bound, so its clock matters little)."""
    if src["kind"] == "sweep":
        return sweep_busy_clock(results, src["exp"], src.get("file", "sweep.json"))
    if src["kind"] == "censored":
        return runs_busy_clock(results, src["exp"])
    if src["kind"] in ("replay", "replay_range"):
        svc = json.loads((results / src["exp"] / "replay.json").read_text())["inputs"]["service_time_exp"]
        return runs_busy_clock(results, svc)
    return None


def _step_clock(results: Path, st: dict) -> float | None:
    """The clock behind a step's capacity: its strict source, unless that is a censored upper bound (P7: O1 strict is
    cited from P4, another card), in which case the relaxed capacity point's."""
    order = [st["relaxed"], st["strict"]] if st["strict"]["kind"] == "censored" else [st["strict"], st["relaxed"]]
    return _src_clock(results, order[0]) or _src_clock(results, order[1])


def f5_resolve(results: Path, spec: list[dict]) -> list[dict] | None:
    """Read every F5 number from results/ (None if a source experiment is missing). Each step also carries the busy
    clock of the card behind its strict value (its relaxed value when strict is censored or has no clock)."""
    steps = []
    for st in spec:
        srcs = [st["strict"]["exp"], st["relaxed"]["exp"], st["tok"]["exp"]]
        if not all((results / e).is_dir() for e in srcs):
            return None
        tok, tok_how = _resolve_tok(results, st["tok"])
        cards = sorted({c for c in (_src_card(results, st["strict"]["exp"]), _src_card(results, st["relaxed"]["exp"]))
                        if c})
        steps.append({"name": st["name"], "vs": st.get("vs"), "strict": _resolve_value(results, st["strict"]),
                      "relaxed": _resolve_value(results, st["relaxed"]), "tok_s": tok, "tok_how": tok_how,
                      "card": ", ".join(cards) or None, "sources": sorted(set(srcs)),
                      "clock_mhz": _step_clock(results, st)})
    return steps


def _span(v: dict) -> tuple[float, float] | None:
    if "lo" in v:
        return (v["lo"], v["hi"])
    if "users" not in v:
        return None  # censored: an upper bound only
    return (v["users"], v["users"])


def f5_table(steps: list[dict]) -> dict:
    """Waterfall rows with the gain over the step each one modifies (``vs``, default: the previous step). A range
    (the baseline's relaxed capacity) gives a gain range [this_lo / ref_hi, this_hi / ref_lo]; a censored value
    gives no ratio. Every step must cite its source experiments."""
    by = {}
    rows = []
    for k, st in enumerate(steps):
        if not st.get("sources"):
            raise ValueError(f"F5 step {st['name']!r} cites no source experiment")
        ref = by.get(st.get("vs")) if st.get("vs") else (rows[k - 1] if k else None)
        row = dict(st)
        for tier in ("strict", "relaxed"):
            a, b = _span(st[tier]), _span(ref[tier]) if ref else None
            row[f"{tier}_gain"] = None if a is None or b is None else (a[0] / b[1], a[1] / b[0])
        row["tok_gain"] = st["tok_s"] / ref["tok_s"] if ref else None
        row["ref"] = ref["name"] if ref else None
        rows.append(row)
        by[st["name"]] = row
    return {"rows": rows}


def _stack_cards(card: str | None) -> str:
    """One card per label line: a step citing two cards (O1) was clipped at the left edge (verifier P7 note 7)."""
    return (card or "?").replace(", ", " +\n")


def plot_f5(t: dict, title: str, out: Path, footer: str | None = None) -> Path:
    plt = _mpl()
    rows = t["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 1.9 + 0.62 * len(rows)), facecolor=SURFACE, sharey=True)
    panels = [("strict", "strict capacity (users, headline)"), ("relaxed", "relaxed capacity (users)"),
              ("tok", "output tokens/s at relaxed capacity")]

    def gtxt(g):
        if g is None:
            return ""
        lo, hi = g
        return f" ×{lo:.2g}" if abs(hi - lo) < 1e-9 * max(1, hi) else f" ×{lo:.2g}–{hi:.2g}"

    for ax, (key, name) in zip(axes, panels, strict=True):
        ax.set_facecolor(SURFACE)
        for y, r in enumerate(rows):
            c = SERIES[3] if r.get("vs") else (BASELINE_COLOR if y == 0 else SERIES[0])
            if key == "tok":
                ax.barh(y, r["tok_s"], height=0.55, color=c, alpha=0.55 if "derived" in r.get("tok_how", "") else 1.0)
                g = gtxt((r["tok_gain"], r["tok_gain"]) if r["tok_gain"] else None)
                ax.annotate(f"{r['tok_s']:.3g}{g}", (r["tok_s"], y), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=7.5)
                continue
            v = dict(r[key])
            v.setdefault("how", "")
            if "users" not in v and "hi" in v:
                v["users"] = v["hi"]
            if "upper" in v:
                ax.scatter([v["upper"]], [y], marker="<", s=60, color=c, zorder=3)
                ax.annotate(f"< {v['upper']:g} (censored)", (v["upper"], y), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=7.5)
                continue
            rep = "replay" in v["how"]
            ax.barh(y, v["users"], height=0.55, color=SURFACE if rep else c, hatch="///" if rep else None,
                    edgecolor=c if rep else SURFACE, linewidth=1.4)
            if "lo" in v:
                ax.errorbar([v["users"]], [y], xerr=[[v["users"] - v["lo"]], [v["hi"] - v["users"]]], fmt="none",
                            ecolor=INK, capsize=3, lw=1)
            txt = f"{v['lo']:.3g}–{v['hi']:.3g}" if "lo" in v else f"{v['users']:.3g}"
            ax.annotate(txt + gtxt(r[f"{key}_gain"]), (v.get("hi", v["users"]), y), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=7.5)
        ax.set_xscale("log")
        lo = min([r["tok_s"] for r in rows] if key == "tok" else
                 [r[key].get("lo", r[key].get("users", r[key].get("upper"))) for r in rows])
        hi = max([r["tok_s"] for r in rows] if key == "tok" else
                 [r[key].get("hi", r[key].get("users", r[key].get("upper"))) for r in rows])
        ax.set_xlim(lo / 2, hi * 8)
        ax.set_title(name, fontsize=9, color=INK)
        ax.grid(True, axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([f"{r['name']}\n[card {_stack_cards(r['card'])}"
                             + (f", {r['clock_mhz']:.0f} MHz]" if r.get("clock_mhz") else "]") for r in rows],
                            fontsize=7.5)
    axes[0].invert_yaxis()
    fig.suptitle(title, fontsize=10, color=INK)
    legend = ("log scale; ×g = gain over the previous step (the ablation: over '+ prefix caching'); "
              "hatched = trace replay (baseline), error bar = its SPEC 7.5 (iii)+(iv) range; ◀ = censored;\n"
              "faded tokens/s = derived (λ × reference n_out), others measured at the capacity point; ")
    footer = footer or ("cards differ between phases (SPEC 7.2): each label names its card and busy SM clock;\n"
                        "capacity follows the power-capped clock (SPEC 7.2 v1.7), so cross-card ratios are not the "
                        "headline: the one-card waterfall is P7-AC0")
    fig.text(0.5, 0.01, legend + footer, ha="center", va="bottom", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.11, 1, 0.94))
    return _save(fig, out)


def sustained_clocks(results: Path, roofs_exp: str, uuid: str) -> list[float]:
    """SPEC 8.4 sustained SM clock (median MHz) of one card in each ``roofs.json`` of an experiment, in run-id order:
    [start, end] for a session that ran the test at its start and end. [] when the card or experiment is absent."""
    d = results / roofs_exp
    if not d.is_dir():
        return []
    out = []
    for f in sorted(d.glob("*/roofs.json")):
        for s in json.loads(f.read_text()).get("sustained") or []:
            if s.get("uuid") == uuid and s.get("sm_clock_mhz_p50") is not None:
                out.append(float(s["sm_clock_mhz_p50"]))
    return out


# --- F7: multi-GPU comparison (P7, SPEC 9.3) ------------------------------------------------------------------------

USERS_PER_RPS = 10  # SPEC 5.3: one user sends a request every 10 s (capacity.py: capacity_users = 10 × λ)


def _open_lower_bound(results: Path, exp: str) -> dict | None:
    """A search that never closed (no ``sweep.json``): the highest offered rate whose run met the SLO with a valid
    send lag is a lower bound on capacity. Runs with an invalid send lag are not evidence either way (SPEC 7.4)."""
    ok = []
    for rd in aggregate.run_dirs(results / exp):
        s = json.loads((rd / "summary.json").read_text())
        rate = json.loads((rd / "meta.json").read_text()).get("offered_rps")
        if rate is not None and (s.get("slo") or {}).get("meets") and (s.get("send_lag_ms") or {}).get("valid"):
            ok.append(float(rate))
    return {"users": USERS_PER_RPS * max(ok), "lower_bound": True} if ok else None


def _run_cards(results: Path, run_dir: Path) -> list[str | None]:
    """Every GPU a run used: ``meta.json → hardware.backend_gpus`` (P7: TP and replica runs), else its one card."""
    bgs = (json.loads((run_dir / "meta.json").read_text()).get("hardware") or {}).get("backend_gpus") or []
    return [g.get("uuid") for g in bgs] if bgs else [run_card(results, run_dir)]


def f7_table(results: Path, spec: dict) -> dict | None:
    """F7 rows (None if an experiment is missing): capacity (strict = relaxed for vLLM, P7 notes 7), its bracket, the
    GPUs it uses, and the scaling efficiency of a replica set against the one-GPU configuration it copies (``scales``):
    users / (n_gpus × one-GPU users). An open search gives a lower bound, and so does its efficiency. ``comm``: the
    per-rank, per-forward-kind comm share of every profiled run that wrote a trace (``hta/comm_share.json``)."""
    rows, by, uuids = [], {}, set()
    for c in spec["capacity"]:
        d = results / c["exp"]
        if not d.is_dir():
            return None
        if (d / "sweep.json").exists():
            sw = json.loads((d / "sweep.json").read_text())
            v = {"users": sw["capacity_users"], "bracket": sw.get("bracket_users"), "lower_bound": False}
        else:
            v = _open_lower_bound(results, c["exp"])
            if v is None:
                return None
            v["bracket"] = None
        full = {u for rd in aggregate.run_dirs(d) for u in _run_cards(results, rd)} - {None}
        uuids |= full
        cards = sorted({_card_label(u) for u in full})
        row = {**c, **v, "card": ", ".join(cards) or None, "sources": [c["exp"]], "efficiency": None,
               "efficiency_is_lower_bound": False}
        if c.get("scales"):
            ref = by[c["scales"]]
            row["efficiency"] = v["users"] / (c["gpus"] / ref["gpus"] * ref["users"])
            row["efficiency_is_lower_bound"] = v["lower_bound"]
        rows.append(row)
        by[c["name"]] = row
    comm = []
    for exp in spec.get("comm") or []:
        for f in sorted((results / exp).glob("*/hta/comm_share.json")):
            cs = json.loads(f.read_text())
            for rank, kinds in cs["per_rank"].items():
                for kind, k in kinds.items():
                    comm.append({"exp": exp, "run_id": f.parent.parent.name, "rank": rank, "kind": kind,
                                 "share_median": k["share_median"], "share_of_total": k["share_of_total"],
                                 "n": k["n"]})
    sustained = {}  # SPEC 8.4 / P7-AC4: each card's sustained clock, [start, end], from the session's roofs runs
    if spec.get("roofs"):
        for u in sorted(uuids):
            clk = sustained_clocks(results, spec["roofs"], u)
            if clk:
                sustained[_card_label(u)] = clk
    return {"rows": rows, "comm": comm, "sustained": sustained}


def plot_f7(t: dict, title: str, out: Path) -> Path:
    plt = _mpl()
    rows = t["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1.5, 1, 0.9]})
    groups = list(dict.fromkeys(r["group"] for r in rows))
    color = {g: SERIES[k] for k, g in enumerate(groups)}
    labels = [f"{r['group']}: {r['name']}\n[{'card' if r['gpus'] == 1 else 'cards'} "
              f"{(r['card'] or '?').replace('GPU-', '').replace(', ', ' + ')}]" for r in rows]
    ax = axes[0]
    for y, r in enumerate(rows):
        c = color[r["group"]]
        ax.barh(y, r["users"], height=0.55, color=SURFACE if r["lower_bound"] else c, edgecolor=c,
                hatch="///" if r["lower_bound"] else None, linewidth=1.4)
        if r["lower_bound"]:
            ax.scatter([r["users"]], [y], marker=">", s=50, color=c, zorder=3)
        txt = (f"≥ {r['users']:.3g} (search open)" if r["lower_bound"] else
               f"{r['users']:.3g}" + (f" [{r['bracket'][0]:.3g}, {r['bracket'][1]:.3g})" if r.get("bracket") else ""))
        ax.annotate(txt, (r["users"], y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(r["users"] for r in rows) * 1.45)
    ax.set_title("capacity (users at the text SLO; strict = relaxed)", fontsize=9)
    ax = axes[1]
    eff = [r for r in rows if r["efficiency"] is not None]
    for y, r in enumerate(eff):
        c = color[r["group"]]
        ax.barh(y, r["efficiency"], height=0.5, color=SURFACE if r["efficiency_is_lower_bound"] else c, edgecolor=c,
                hatch="///" if r["efficiency_is_lower_bound"] else None, linewidth=1.4)
        ax.annotate(("≥ " if r["efficiency_is_lower_bound"] else "") + f"{r['efficiency']:.2f}", (r["efficiency"], y),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.5)
    ax.axvline(1.0, color=SLO_INK, lw=1, ls="--")
    ax.set_yticks(range(len(eff)))
    ax.set_yticklabels([f"{r['group']}: {r['name']}\nvs 2 × {r['scales']}" for r in eff], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.3)
    ax.set_title("scaling efficiency = users / (2 × one GPU)", fontsize=9)
    ax = axes[2]
    kinds = [k for k in ("decode", "mixed", "prefill") if any(c["kind"] == k for c in t["comm"])]
    for x, k in enumerate(kinds):
        vals = [c["share_median"] for c in t["comm"] if c["kind"] == k]
        ax.bar(x, _median(vals) * 100, width=0.55, color=SERIES[0], alpha=0.35)
        ax.scatter([x] * len(vals), [v * 100 for v in vals], color=SERIES[0], s=22, zorder=3)
        ax.annotate("–".join(f"{v * 100:.1f}" for v in sorted(vals)) + " %", (x, max(vals) * 100), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(kinds)))
    ax.set_xticklabels([f"{k}\nforwards" for k in kinds], fontsize=7.5)
    ax.set_ylabel("comm kernel time / forward span (%)")
    n_runs = len({c["run_id"] for c in t["comm"]})
    ax.set_title(f"LLM-L FP16 TP=2 comm share\n(rank 0 only, {n_runs} runs at 1 req/s, p7e)", fontsize=9)
    ax.set_ylim(0, max([c["share_median"] for c in t["comm"]] or [0.1]) * 100 * 1.3)
    for a in axes:
        a.set_facecolor(SURFACE)
        a.grid(True, axis="x" if a is not axes[2] else "y", color=GRID, lw=0.6)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.suptitle(title, fontsize=10)
    fig.text(0.5, 0.01, "hatched = lower bound (the 2-replica LLM-S search never closed: higher probes were send-lag "
             "invalid); FP16 8B does not fit on one T4, so TP=2 has no one-GPU reference;\ncomm = vLLM custom "
             "all-reduce + NCCL broadcast/SendRecv kernel time inside each forward on rank 0 (includes waiting for "
             "rank 1); dots = runs, bar = median" + ("\nSPEC 8.4 sustained SM clock (start → end): " + "; ".join(
                 f"{k} {' → '.join(f'{c:.0f}' for c in v)} MHz" for k, v in t.get("sustained", {}).items())
                 if t.get("sustained") else ""), ha="center", va="bottom", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.14, 1, 0.93))
    return _save(fig, out)


# --- head-of-line blocking (P4-AC4) --------------------------------------------------------------------------------

def server_batches(run_dir: Path) -> list[dict]:
    """The O1 server's per-batch records (``batch {json}`` lines in server.log), on the client's clock."""
    log = run_dir / "server.log"
    if not log.exists():
        return []
    return [json.loads(x[6:]) for x in log.read_text(errors="replace").splitlines() if x.startswith("batch {")]


def hol_table(run_dir: Path) -> dict:
    """Per measured request: arrival, TTFT, whether the GPU was busy with an earlier batch when it arrived, and how
    long it was blocked behind that batch (arrival → that batch's end). Request-level batching cannot add a request
    to a running batch, so a request arriving mid-batch waits for the whole batch: head-of-line blocking (H3)."""
    meta = json.loads((run_dir / "meta.json").read_text())
    recs = [r for r in aggregate.load_requests(run_dir) if not r.get("warmup") and r.get("status") == "ok"]
    bat = sorted(server_batches(run_dir), key=lambda b: b["t_start_ns"])
    t0 = min([r["t_send_ns"] for r in recs] + [b["t_start_ns"] for b in bat]) if recs else 0
    rows = []
    for r in recs:
        # strictly after the start: a batch holds only requests enqueued before it started
        busy = next((b for b in bat if b["t_start_ns"] < r["t_send_ns"] < b["t_end_ns"]), None)
        rows.append({"t_arr_s": (r["t_send_ns"] - t0) / 1e9, "ttft_s": metrics.ttft_s(r),
                     "busy_at_arrival": busy is not None,
                     "blocked_s": None if busy is None else (busy["t_end_ns"] - r["t_send_ns"]) / 1e9})
    spans = [{"t0_s": (b["t_start_ns"] - t0) / 1e9, "t1_s": (b["t_end_ns"] - t0) / 1e9, "size": len(b["gen_lens"]),
              "prefill_s": b.get("prefill_s")} for b in bat]
    busy = [x for x in rows if x["busy_at_arrival"]]
    idle = [x for x in rows if not x["busy_at_arrival"]]

    def p(xs, q):
        return metrics.percentile([x["ttft_s"] for x in xs], q) if xs else None

    return {"run_id": run_dir.name, "exp_id": meta["exp_id"], "offered_rps": meta.get("offered_rps"),
            "config": config_label(meta["config"]["backend"]), "model": meta["models"][0]["id"],
            "platform": meta["platform"], "rows": rows, "batches": spans,
            "n_busy": len(busy), "n_idle": len(idle), "ttft_p50_busy_s": p(busy, 50), "ttft_p50_idle_s": p(idle, 50),
            "ttft_p95_busy_s": p(busy, 95), "ttft_p95_idle_s": p(idle, 95),
            "blocked_p50_s": metrics.percentile([x["blocked_s"] for x in busy], 50) if busy else None}


def hol_runs(results: Path) -> list[tuple[str, Path]]:
    """One representative run per non-profiled ``hf_batched`` load experiment: at the highest offered rate whose
    point meets the relaxed SLO (else the lowest rate), the repeat with the median P95 TTFT."""
    out = []
    for exp in _experiments(results):
        rds = aggregate.run_dirs(exp)
        meta = json.loads((rds[0] / "meta.json").read_text())
        if meta["config"]["backend"]["name"] != "hf_batched" or _profiled(exp) or not server_batches(rds[0]):
            continue
        agg = aggregate.aggregate_experiment(exp)
        pts = [q for q in agg["points"] if q["offered_rps"] is not None and q["n_valid"]]
        if not pts:
            continue
        ok = [q for q in pts if (q.get("verdict_relaxed") or {}).get("meets")]
        pt = max(ok, key=lambda q: q["offered_rps"]) if ok else min(pts, key=lambda q: q["offered_rps"])
        cand = []
        for rid in pt["run_ids"]:
            sm = json.loads((exp / rid / "summary.json").read_text())
            cand.append((sm["latency"]["ttft_s"]["p95"] or float("inf"), rid))
        cand.sort()
        out.append((exp.name, exp / cand[len(cand) // 2][1]))
    return out


def plot_hol(t: dict, out: Path) -> Path:
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    ax.set_facecolor(SURFACE)
    for i, b in enumerate(t["batches"]):
        ax.axvspan(b["t0_s"], b["t1_s"], color=GRID, alpha=0.9 if i % 2 else 0.55, lw=0, zorder=0)
    busy = [r for r in t["rows"] if r["busy_at_arrival"]]
    idle = [r for r in t["rows"] if not r["busy_at_arrival"]]
    for rows, c, lab in ((idle, SERIES[0], "arrived while the GPU was idle"),
                         (busy, SERIES[1], "arrived during a running batch (blocked)")):
        ax.scatter([r["t_arr_s"] for r in rows], [r["ttft_s"] for r in rows], s=18, color=c, zorder=3, label=lab)
    ax.set_xlabel("arrival time (s); grey bands = batches running on the GPU")
    ax.set_ylabel("TTFT (s)")
    ax2 = axes[1]
    ax2.set_facecolor(SURFACE)
    for rows, c, lab in ((idle, SERIES[0], "idle at arrival"), (busy, SERIES[1], "busy at arrival")):
        xs = sorted(r["ttft_s"] for r in rows)
        if xs:
            ax2.step(xs, [(k + 1) / len(xs) for k in range(len(xs))], where="post", color=c, lw=2,
                     label=f"{lab} (n={len(xs)})")
    ax2.set_xlabel("TTFT (s)")
    ax2.set_ylabel("fraction of requests")
    ax2.axhline(0.95, color=SLO_INK, lw=0.8, ls=":")
    for a in axes:
        for bound, name in ((metrics.TEXT_SLO.ttft_p95_max_s, "strict"),
                            (metrics.TEXT_RELAXED_SLO.ttft_p95_max_s, "relaxed")):
            if a is ax:
                a.axhline(bound, color=SLO_INK, lw=1, ls="--" if name == "strict" else (0, (1, 2)), zorder=1)
            else:
                a.axvline(bound, color=SLO_INK, lw=1, ls="--" if name == "strict" else (0, (1, 2)), zorder=1)
        a.grid(True, color=GRID, lw=0.6)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.legend(fontsize=7.5, frameon=False, loc="upper left")
    rate = "" if t["offered_rps"] is None else f" at λ = {t['offered_rps']:g} req/s"
    fig.suptitle(f"Head-of-line blocking: {t['config']}{rate} ({t['model']}, {t['platform']})\n"
                 f"run {t['exp_id']}/{t['run_id']}", fontsize=10, color=INK)
    med = "n/a" if t["blocked_p50_s"] is None else f"{t['blocked_p50_s']:.2f} s"
    fig.text(0.5, 0.01, f"request-level batching: a running batch admits no request; blocked requests wait for "
             f"the running batch to finish (median wait for it {med}). Dashed = strict SLO 1 s, dotted = relaxed 5 s",
             ha="center", va="bottom", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    return _save(fig, out)


def _mpl():
    import os

    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.8})
    return plt


# --- F6: HTA temporal breakdown, baseline → best (SPEC 8.2, 9.3; P8-AC1) ---------------------------------------------

def _f6_run(rd: Path) -> dict | None:
    import csv

    f = rd / "hta" / "temporal_breakdown.csv"
    if not f.exists():
        return None
    with open(f, newline="") as fh:
        row = next(csv.DictReader(fh))
    return {"idle": float(row["idle_time_pctg"]), "compute": float(row["compute_time_pctg"]),
            "non_compute": float(row["non_compute_time_pctg"])}


def f6_table(results: Path, spec: list[dict]) -> dict:
    """One row per configuration: ``{"name", "exp"}``. Per row, the median over its profiled runs of HTA's temporal
    breakdown (percent of the trace's GPU time span that is compute, non-compute and idle), the idle min–max, the
    offered rate (``meta.json → offered_rps``) and the card. Rows whose experiment (or HTA output) is missing are
    skipped."""
    rows = []
    for sp in spec:
        exp = results / sp["exp"]
        if not exp.is_dir():
            continue
        runs = [(rd, _f6_run(rd)) for rd in aggregate.run_dirs(exp)]
        runs = [(rd, t) for rd, t in runs if t is not None]
        if not runs:
            continue
        metas = [json.loads((rd / "meta.json").read_text()) for rd, _ in runs]
        idle = [t["idle"] for _, t in runs]
        rows.append({"name": sp["name"], "exp": sp["exp"], "run_ids": [rd.name for rd, _ in runs],
                     "n_runs": len(runs), "offered_rps": _median([m.get("offered_rps") for m in metas
                                                                   if m.get("offered_rps") is not None]),
                     "card": run_card(results, runs[0][0]),
                     "idle_pct": _median(idle), "idle_range": (min(idle), max(idle)),
                     "compute_pct": _median([t["compute"] for _, t in runs]),
                     "non_compute_pct": _median([t["non_compute"] for _, t in runs])})
    return {"rows": rows}


def plot_f6(t: dict, title: str, out: Path) -> Path:
    plt = _mpl()
    rows = t["rows"]
    fig, ax = plt.subplots(figsize=(11.5, 1.6 + 0.62 * len(rows)), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    parts = [("compute_pct", "compute (kernels)", SERIES[0]), ("non_compute_pct", "non-compute (memcpy/memset)",
                                                               SERIES[1]), ("idle_pct", "GPU idle", GRID)]
    for y, r in enumerate(rows):
        left = 0.0
        for key, name, c in parts:
            v = r[key]
            ax.barh(y, v, left=left, height=0.55, color=c, edgecolor=INK2 if key == "idle_pct" else SURFACE,
                    lw=0.6, label=name if y == 0 else None)
            if v >= 6:
                ax.text(left + v / 2, y, f"{v:.0f} %", ha="center", va="center", fontsize=8,
                        color=INK if key == "idle_pct" else "white")
            left += v
        lo, hi = r["idle_range"]
        ax.plot([100 - hi, 100 - lo], [y + 0.36] * 2, color=INK2, lw=1.2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['name']}\n{r['exp']}, {r['offered_rps']:g} req/s, {r['n_runs']} runs, "
                        f"card {_card_label(r['card']) or '?'}" for r in rows], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of the profiled window's GPU time span (%), median over runs; "
                  "line under a bar = where idle starts, min–max over runs")
    ax.legend(fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    fig.suptitle(title, fontsize=10, color=INK, y=0.99)
    fig.tight_layout(rect=(0.01, 0, 0.99, 0.93))
    return _save(fig, out)


# --- Fq: quality per configuration (SPEC 5.2, 5.4, 9.3; P8-AC1) -----------------------------------------------------

def _fq_runs(results: Path, exp: str) -> list[dict]:
    d = results / exp
    if not d.is_dir():
        return []
    out = []
    for rd in aggregate.run_dirs(d):
        if not (rd / "quality.json").exists() or not (rd / "summary.json").exists():
            continue
        q = json.loads((rd / "quality.json").read_text())
        s = json.loads((rd / "summary.json").read_text())
        m = q.get("measured") or {}
        wer = q.get("wer_measured", q.get("wer"))
        out.append({"run_id": rd.name, "rd": rd, "n": m.get("n"), "chrf": m.get("chrf_pp"), "bleu": m.get("bleu"),
                    "wer": wer, "n_out": (s.get("output_len") or {}).get("mean"),
                    "cap_hit": (s.get("cap_hit") or {}).get("rate")})
    return [r for r in out if r["chrf"] is not None]


def fq_table(results: Path, spec: list[dict], ref_exp: str) -> dict:
    """One row per configuration (``{"name", "exp", "model"}``): medians over its runs of chrF++, BLEU, WER (speech
    only), mean n_out and cap-hit rate, with the chrF++ min–max. Against the reference (``ref_exp``, the P3 baseline):
    the chrF++ difference and the SPEC 5.4 guard (cap-hit more than 2 pp above the reference, or mean n_out more than
    10 % from it). Rows whose experiment is missing are skipped."""
    ref_runs = _fq_runs(results, ref_exp)
    ref = None
    if ref_runs:
        ref = {k: _median([r[k] for r in ref_runs]) for k in ("chrf", "n_out", "cap_hit")}
    rows = []
    for sp in spec:
        runs = _fq_runs(results, sp["exp"])
        if not runs:
            continue
        chrf = [r["chrf"] for r in runs]
        wers = [r["wer"] for r in runs if r["wer"] is not None]
        row = {"name": sp["name"], "exp": sp["exp"], "model": sp.get("model"), "run_ids": [r["run_id"] for r in runs],
               "n_runs": len(runs), "n_measured": _median([r["n"] for r in runs if r["n"] is not None]),
               "card": run_card(results, runs[0]["rd"]), "chrf": _median(chrf), "chrf_range": (min(chrf), max(chrf)),
               "bleu": _median([r["bleu"] for r in runs if r["bleu"] is not None]),
               "wer": _median(wers) if wers else None,
               "n_out": _median([r["n_out"] for r in runs if r["n_out"] is not None]),
               "cap_hit": _median([r["cap_hit"] for r in runs if r["cap_hit"] is not None]),
               "d_chrf": None, "d_cap_hit_pp": None, "d_n_out_rel": None, "guard_tripped": None}
        if ref and row["n_out"] is not None and row["cap_hit"] is not None:
            row["d_chrf"] = row["chrf"] - ref["chrf"]
            row["d_cap_hit_pp"] = 100.0 * (row["cap_hit"] - ref["cap_hit"])
            row["d_n_out_rel"] = row["n_out"] / ref["n_out"] - 1.0
            row["guard_tripped"] = bool(row["d_cap_hit_pp"] > 2.0 or abs(row["d_n_out_rel"]) > 0.10)
        rows.append(row)
    return {"ref_exp": ref_exp, "ref": ref, "rows": rows}


def plot_fq(t: dict, title: str, out: Path) -> Path:
    plt = _mpl()
    rows = t["rows"]
    fig, ax = plt.subplots(figsize=(12, 1.7 + 0.5 * len(rows)), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    models = sorted({r["model"] for r in rows}, key=str)
    for y, r in enumerate(rows):
        c = SERIES[models.index(r["model"]) % len(SERIES)]
        ax.barh(y, r["chrf"], height=0.55, color=c, label=r["model"] if r["model"] not in
                [rows[k]["model"] for k in range(y)] else None)
        lo, hi = r["chrf_range"]
        if hi > lo:
            ax.plot([lo, hi], [y, y], color=INK, lw=1.2)
        txt = f"chrF++ {r['chrf']:.2f}"
        if r["d_chrf"] is not None and y:
            txt += f" ({r['d_chrf']:+.2f})"
        txt += f"   BLEU {r['bleu']:.2f}"
        if r["wer"] is not None:
            txt += f"   ASR WER {100 * r['wer']:.2f} %"
        txt += f"   n_out {r['n_out']:.1f}, cap-hit {100 * r['cap_hit']:.1f} %"
        if r["guard_tripped"]:
            txt += "   SPEC 5.4 guard exceeded"
        ax.text(r["chrf"] + 0.4, y, txt, va="center", fontsize=7.5, color=INK)
    ref = t["ref"]
    if ref:
        ax.axvline(ref["chrf"], color=INK2, ls="--", lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['name']}\n{r['exp']}, {r['n_runs']} runs × {r['n_measured']:.0f} req, card "
                        f"{_card_label(r['card']) or '?'}" for r in rows], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("chrF++ on the 265 FLEURS test sentences, median over runs (dashed = P3 reference; "
                  "brackets = difference from it)")
    ax.legend(fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.suptitle(title, fontsize=10, color=INK, y=0.99)
    fig.tight_layout(rect=(0.01, 0, 0.99, 0.94))
    return _save(fig, out)


# --- F8: speech pipeline per-stage latency (P6-AC3, SPEC 9.3) -------------------------------------------------------

F8_TTFT_PARTS = [("gateway_other_ms", "gateway + HTTP"), ("asr_queue_ms", "ASR queue"),
                 ("asr_compute_ms", "ASR compute (GPU call)"),
                 ("asr_http_ms", "ASR other: gateway-measured ASR − queue − compute (P50s; includes queueing)"),
                 ("llm_ttft_ms", "LLM time to first token")]


def f8_table(results: Path, levels: list[dict]) -> dict:
    """One row per load level (P6-AC3 v1.7): ``{"label", "exp", "run_ids"}`` (``run_ids`` None = every run of the
    experiment). A level is named by the rate actually measured relative to the measured capacity; a level with
    fewer than 3 runs is flagged (``few_runs``). Per level: the median over its runs (valid send lag) of each stage's
    P50 and P95 (``summary.json → speech.stages_ms``). ``asr_http_ms`` = ASR as the gateway measured it − queue −
    compute (the ASR server's HTTP, multipart and WAV decoding). The TTFT_speech parts add up to the P50 only
    approximately: medians of percentiles of different stages are not additive; the measured P50 TTFT_speech is drawn
    as a marker. Levels whose experiment is missing are skipped."""
    import statistics

    rows = []
    for lv in levels:
        exp = lv["exp"]
        if not (results / exp).is_dir():
            continue
        rds = aggregate.run_dirs(results / exp)
        if lv.get("run_ids") is not None:
            rds = [rd for rd in rds if rd.name in set(lv["run_ids"])]
        sums = [json.loads((rd / "summary.json").read_text()) for rd in rds]
        sums = [x for x in sums if x["send_lag_ms"]["valid"] and x.get("speech")]
        if not sums:
            continue
        metas = [json.loads((rd / "meta.json").read_text()) for rd in rds]
        rates = sorted({m.get("offered_rps") for m in metas}, key=lambda r: (r is None, r))

        def med(stage, q, sums=sums):
            v = [x["speech"]["stages_ms"][stage][q] for x in sums if x["speech"]["stages_ms"][stage][q] is not None]
            return statistics.median(v) if v else None

        row = {"level": lv["label"], "exp_id": exp, "run_ids": [x["run_id"] for x in sums], "n_runs": len(sums),
               "few_runs": len(sums) < 3, "offered_rps": rates[0] if len(rates) == 1 else rates,
               "achieved_rps": statistics.median(x["achieved_rps"] for x in sums),
               "card": _card_label(run_card(results, rds[0])),
               "asr_batching": ((metas[0]["config"].get("speech") or {}).get("asr_config") or {}).get("batching")}
        for st in ("upload_ms", "asr_gateway_ms", "asr_queue_ms", "asr_compute_ms", "asr_encoder_ms",
                   "gateway_other_ms", "llm_ttft_ms", "decode_ms", "ttft_speech_ms"):
            row[st] = {"p50": med(st, "p50"), "p95": med(st, "p95")}
        g, q, c = row["asr_gateway_ms"]["p50"], row["asr_queue_ms"]["p50"], row["asr_compute_ms"]["p50"]
        row["asr_http_ms"] = {"p50": None if None in (g, q, c) else max(g - q - c, 0.0), "p95": None}
        rows.append(row)
    return {"rows": rows}


def _f8_ylabel(r: dict) -> str:
    rate = r["offered_rps"]
    rate = "back to back" if rate is None else (f"{rate:g} req/s" if not isinstance(rate, list) else str(rate))
    rate += f", achieved {r['achieved_rps']:.3g}"
    runs = f"{r['n_runs']} run" + ("s" if r["n_runs"] != 1 else "") + (" (< 3)" if r["few_runs"] else "")
    return f"{r['level']}\n{rate}, {runs} [card {r['card']}]"


def plot_f8(t: dict, title: str, out: Path) -> Path:
    plt = _mpl()
    rows = t["rows"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 1.9 + 0.7 * len(rows)), facecolor=SURFACE, sharey=True,
                                  gridspec_kw={"width_ratios": [3, 1.3]})
    for a in (ax, ax2):
        a.set_facecolor(SURFACE)
        a.grid(True, axis="x", color=GRID, lw=0.6)
        a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    for y, r in enumerate(rows):
        left = 0.0
        for k, (key, name) in enumerate(F8_TTFT_PARTS):
            v = r[key]["p50"] or 0.0
            ax.barh(y, v, left=left, height=0.55, color=SERIES[k % len(SERIES)], edgecolor=SURFACE,
                    label=name if y == 0 else None)
            if v > 40:
                ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white")
            left += v
        m = r["ttft_speech_ms"]
        if m["p50"] is not None:
            ax.plot([m["p50"]] * 2, [y - 0.36, y + 0.36], color=INK, lw=1.6,
                    label="measured P50 TTFT_speech" if y == 0 else None)
        if m["p95"] is not None:
            ax.plot(m["p95"], y, marker="|", ms=14, color=INK2, label="measured P95 TTFT_speech" if y == 0 else None)
        d = r["decode_ms"]
        ax2.barh(y, (d["p50"] or 0) / 1e3, height=0.55, color=SERIES[5 % len(SERIES)])
        if d["p95"] is not None:
            ax2.plot(d["p95"] / 1e3, y, marker="|", ms=14, color=INK2)
    ax.axvline(1500, color=INK2, ls="--", lw=1)
    ax.text(1500, -0.6, " speech SLO 1.5 s (P95)", fontsize=7.5, color=INK2, va="bottom")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([_f8_ylabel(r) for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("time to first Hindi token after upload (ms): P50 of each stage, median over runs")
    ax2.set_xlabel("decode, first → last token (s)\nP50 bar, P95 tick")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3)
    fig.suptitle(title, fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.14, 1, 0.94))
    return _save(fig, out)


def _save(fig, out: Path) -> Path:
    import matplotlib.pyplot as plt

    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "-" for ch in s).strip("-").lower()


def make_all(root: Path) -> list[Path]:
    results, out_dir = root / "results", root / "report" / "figures"
    written, replay_index, f1_index, f3_index = [], {}, {}, {}
    for rd in f1_runs(results):
        t = f1_table(results, rd)
        tag = "dev-only, M1" if t["device"] == "mps" else t["device"]
        path = plot_f1(t, f"F1 decode step vs batch size: {t['model']} ({tag})",
                       out_dir / f"F1_batch_{_slug(t['exp_id'])}_{_slug(t['run_id'])}.png")
        written.append(path)
        f1_index[path.name] = {k: t[k] for k in ("run_id", "roofs_match", "overhead_ms", "crossover_batch")}
    groups, reps = f2_groups(results), f2_replays(results)
    for (plat, model) in sorted(set(groups) | set(reps)):
        aggs, rps = groups.get((plat, model), []), reps.get((plat, model), [])
        tag = "dev-only, M1" if plat == "mac" else plat
        if model == "fake":
            tag += ", fake backend: harness check, not a model result"
        title = f"F2 latency vs offered load: {model} ({tag})"
        text = all(a.get("slo", "text") == "text" for a in aggs)
        speech = bool(aggs) and all(a.get("slo") == "speech" for a in aggs)  # P6: speech groups (group_model)
        slo = metrics.SPEECH_SLO if speech else metrics.TEXT_SLO
        path = plot_f2(aggs, title, out_dir / f"F2_latency_{_slug(plat)}_{_slug(model)}.png", replays=rps,
                       relaxed=metrics.TEXT_RELAXED_SLO if text else None, slo=slo)
        written.append(path)
        if rps:
            replay_index[path.name] = [r["exp_id"] for r in rps]
        # a group spanning phases also gets one F2 per phase (P5: ~30 curves in one figure were unreadable)
        phases = sorted({x.get("phase") for x in aggs + rps} - {None})
        if len(phases) > 1:
            for ph in phases:
                pa, pr = [a for a in aggs if a.get("phase") == ph], [r for r in rps if r.get("phase") == ph]
                written.append(plot_f2(pa, f"{title}, P{ph} only", replays=pr,
                                       out=out_dir / f"F2_latency_{_slug(plat)}_{_slug(model)}_p{ph}.png",
                                       relaxed=metrics.TEXT_RELAXED_SLO if text else None, slo=slo))
    for (plat, model), cfgs in sorted(f3_groups(results).items()):
        if model == "fake":
            continue
        tag = "dev-only, M1" if plat == "mac" else plat
        path = plot_f3(cfgs, f"F3 capacity per configuration: {model} ({tag})",
                       out_dir / f"F3_capacity_{_slug(plat)}_{_slug(model)}.png", tiers=f3_tiers(model))
        written.append(path)
        f3_index[path.name] = cfgs
    from llmserve.analysis import figure_specs

    if all((results / e).is_dir() for e in figure_specs.F4_EXPERIMENTS):
        written.append(plot_f4(f4_table(results, figure_specs.F4_EXPERIMENTS), out_dir / "F4_memory_p5.png"))
    f5_keys = ("name", "strict", "relaxed", "tok_s", "tok_how", "card", "clock_mhz", "sources", "ref", "strict_gain",
               "relaxed_gain", "tok_gain")
    f5_index = f5_p6a_index = None
    f5_p7 = f5_resolve(results, figure_specs.F5_STEPS_P7)
    if f5_p7:  # P7-AC0 (SPEC 9.3 v1.7): the F5, one card in one session, its sustained clock in the caption
        f5 = f5_table(f5_p7)
        card = _card_label(figure_specs.F5_P7_CARD)
        clk = sustained_clocks(results, figure_specs.F5_P7_ROOFS, figure_specs.F5_P7_CARD)
        clk_txt = " → ".join(f"{c:.0f}" for c in clk) + " MHz (start → end)" if clk else "not recorded"
        written.append(plot_f5(f5, f"F5 waterfall: LLM-S (Llama-3.2-3B-Instruct), text SLO, one T4 ({card}) in "
                               f"session p7a, sustained SM clock {clk_txt}", out_dir / "F5_waterfall.png",
                               footer=f"every bar from card {card} in session p7a (P7-AC0), except O1 strict: "
                                      "censored, cited from P4 (another card);\nlabels give each step's busy SM "
                                      f"clock; SPEC 8.4 sustained clock of {card}: {clk_txt} "
                                      f"({figure_specs.F5_P7_ROOFS})"))
        f5_index = {"card": figure_specs.F5_P7_CARD, "sustained_clock_mhz": clk,
                    "rows": [{k: r[k] for k in f5_keys} for r in f5["rows"]]}
    f5_steps = f5_resolve(results, figure_specs.F5_STEPS)
    if f5_steps:  # the p6a re-check (cross-card): a labelled secondary figure from P7 on (SPEC 9.3 v1.7)
        f5 = f5_table(f5_steps)
        written.append(plot_f5(f5, "F5 (secondary, cards differ): LLM-S on one T4 per step, text SLO; O2/O3 = p6a "
                               "re-check (60 s windows)", out_dir / "F5_waterfall_p6a.png"))
        f5_p6a_index = [{k: r[k] for k in f5_keys} for r in f5["rows"]]
    f5_p5 = f5_resolve(results, figure_specs.F5_STEPS_P5)
    if f5_p5:  # P6-AC0(c): the P5 values alongside, labelled with their protocol
        written.append(plot_f5(f5_table(f5_p5), f"F5 (secondary): P5 session-2 values, {P5_PROTOCOL}",
                               out_dir / "F5_waterfall_p5_v15.png"))
    f7_index = None
    t7 = f7_table(results, figure_specs.F7)
    if t7:
        written.append(plot_f7(t7, "F7 multi-GPU: two T4s, text SLO (p7b capacities, p7e comm share)",
                               out_dir / "F7_multigpu.png"))
        f7_index = t7
    if figure_specs.F8_LEVELS:
        t8 = f8_table(results, figure_specs.F8_LEVELS)
        if t8["rows"]:
            written.append(plot_f8(t8, "F8 speech pipeline: where the time to first token goes (ASR + LLM-S, one T4)",
                                   out_dir / "F8_speech_stages.png"))
    f6_index = fq_index = None
    t6 = f6_table(results, figure_specs.F6)
    if t6["rows"]:
        written.append(plot_f6(t6, "F6 HTA temporal breakdown under load: where the GPU's time goes, baseline → best "
                                   "(LLM-S, one T4 per row)", out_dir / "F6_hta_temporal.png"))
        f6_index = t6
    tq = fq_table(results, figure_specs.FQ, figure_specs.FQ_REF)
    if tq["rows"]:
        written.append(plot_fq(tq, "Fq translation quality per configuration (FLEURS en→hi test, greedy decoding)",
                               out_dir / "Fq_quality.png"))
        fq_index = tq
    for exp, rd in hol_runs(results):
        path = plot_hol(hol_table(rd), out_dir / f"HoL_{_slug(exp)}_{_slug(rd.name)}.png")
        written.append(path)
    from llmserve.analysis import roofline_phases

    r_written, r_index = roofline_phases.make(results, out_dir)
    written.extend(r_written)
    index = {"figures": [str(p.relative_to(root)) for p in written], "source": "results/ only",
             "replays": replay_index, "f1": f1_index, "f3": f3_index, "f5": f5_index, "f5_p6a": f5_p6a_index,
             "f7": f7_index, "f6": f6_index, "fq": fq_index, "roofline_phases": r_index}
    (out_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return written
