"""Batching simulator: **predicted** TTFT/TPOT and capacity of the O1 request-level batcher (P4 planning aid).

Everything this module outputs is a **prediction**, never a measurement. It is used to choose the two policy
settings for the real capacity sweeps and their ``start_rps``, and to state a prediction before the sweep runs
(hypothesis → change → measurement). It never replaces a sweep (SPEC 7.3: batched backends are swept for real; trace
replay, SPEC 7.5, is valid only for one-at-a-time servers).

**How it works.** A discrete-event simulation on a virtual clock that drives the *same* policy objects the server
uses (``hf_batched.StaticPolicy`` / ``DynamicPolicy``), so batch formation, timeouts and FIFO order are the server's
own code. The GPU runs one batch at a time, to completion (request-level batching):

    batch of B requests, prompts padded to L = max(n_in), D = max(n_out) - 1 decode steps
    t_first      = t_start + prefill(B, L)                         every row's first token
    t_token(k)   = t_first + Σ_{j<k} step(B, L + j + 1)            row r's k-th token, k < n_out(r)
    t_end        = t_first + Σ_{j<D} step(B, L + j + 1)            finished rows are still computed (idle slots)
    TTFT_r = t_first - arrival_r;  TPOT_r = (t_token(n_out-1) - t_first) / (n_out - 1)

**Step-time model** (``StepModel``): prefill(B, L) = p0 + p_seq·B + p_tok·B·L and step(B, ctx) = s0 + s_seq·B +
s_ctx·B·ctx. Three ways to set it:
- ``fake``: the fake batch model's own schedule (exact; used to validate the simulator against the real server);
- ``roofline``: the roofline lower bound (``analysis.roofline``) plus a fixed per-step / per-prefill overhead taken
  from the measured one-at-a-time baseline (B = 1). Assumes the overhead does not grow with B. Before any batched
  measurement exists;
- ``fit``: relative least squares on a ``llmserve batchbench`` run (every decode step of every repeat, with its batch
  size and context; every prefill with its B and padded length), optionally plus the server's own per-batch log under
  real load, which adds the server's per-step overhead (``--server-runs``). Once batch A has run.

**Per-sample lengths.** n_in (prompt tokens) and n_out (natural output tokens) per test sample, from the baseline's
back-to-back service-time runs (``req done`` lines in server.log, in request order, and the client records); greedy
outputs are assumed the same under batching (P4-AC5 measures how far FP16 batching changes them).

Not modelled: HTTP/asyncio overhead beyond what the calibration absorbs; card-to-card speed differences.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from llmserve.analysis import metrics


@dataclass(frozen=True)
class StepModel:
    p0: float
    p_seq: float
    p_tok: float
    s0: float
    s_seq: float
    s_ctx: float
    source: str = ""

    def prefill_s(self, b: int, length: int) -> float:
        return self.p0 + self.p_seq * b + self.p_tok * b * length

    def step_s(self, b: int, ctx: int) -> float:
        return self.s0 + self.s_seq * b + self.s_ctx * b * ctx

    @classmethod
    def fake(cls, timing) -> StepModel:
        """``config.FakeBatchTiming``: prefill_ms + prefill_ms_per_seq·B; step_ms + step_ms_per_seq·B."""
        return cls(p0=timing.prefill_ms / 1e3, p_seq=timing.prefill_ms_per_seq / 1e3, p_tok=0.0,
                   s0=timing.step_ms / 1e3, s_seq=timing.step_ms_per_seq / 1e3, s_ctx=0.0,
                   source="fake batch model (exact schedule)")

    @classmethod
    def roofline(cls, *, weight_bytes: float, n_params: float, kv_bytes_per_token: float, roofs,
                 base_tpot_s: float, base_ttft_s: float, base_n_in: float, base_ctx: float) -> StepModel:
        """Roofline + fixed overheads calibrated at B = 1 on the baseline's measured medians (TPOT at context
        ``base_ctx``, TTFT for a prompt of ``base_n_in`` tokens; client-side, so HTTP is inside the overhead)."""
        bw, tf = roofs.bw_gbps * 1e9, roofs.tflops_sustained * 1e12
        s0_roof, s_ctx = weight_bytes / bw, kv_bytes_per_token / bw
        step_over = base_tpot_s - (s0_roof + s_ctx * base_ctx)
        p_tok = 2.0 * n_params / tf
        return cls(p0=base_ttft_s - p_tok * base_n_in, p_seq=0.0, p_tok=p_tok, s0=s0_roof + step_over, s_seq=0.0,
                   s_ctx=s_ctx, source=(f"roofline (BW {roofs.bw_gbps:.1f} GB/s, F {roofs.tflops_sustained:.1f} "
                                        f"TFLOP/s, roofs {roofs.exp_id}/{roofs.run_id}) + B=1 overhead "
                                        f"{step_over * 1e3:.1f} ms/step"))

    @classmethod
    def fit(cls, bb: dict, server_batches: Sequence[dict] = ()) -> StepModel:
        """Least squares on a batchbench.json: decode steps on [1, B, B·ctx], prefills on [1, B, B·L].

        **Relative** least squares (each row divided by its measured value), so B = 1 counts as much as B = 64: an
        absolute fit is dominated by the large-B rows and can miss B = 1 by 2× (P4 batch A: prefill intercept −64 ms).

        ``server_batches``: the O1 server's own ``batch {json}`` records under real load (``figures.server_batches``).
        The server does per-token CPU work (detokenise, stream each row) inside its decode loop, which batchbench's
        bare loop does not; P4 batch A measured ~39 ms/step at B = 1 in the server against 35.5 ms in batchbench.
        Server rows get an extra constant column (steps and prefill) that only they switch on, so batchbench fixes the
        GPU terms over B = 1..64 and the server rows fit only the server's overhead. The returned model includes it.
        Only a constant: server batches under load are small (B ≤ 6 in the bring-up), and a fitted per-row server
        term came out negative there (−0.8 ms·B), which would extrapolate to a server faster than the bare loop at
        large B."""
        import numpy as np

        xs, ys, xp, yp = [], [], [], []
        srv = bool(server_batches)
        for p in bb["points"]:
            if p["oom"]:
                continue
            b = p["batch_size"]
            for r in p["repeats"]:
                lmax = r["prompt_max"]
                for j, s in enumerate(r["step_s"]):
                    xs.append([1.0, b, b * (lmax + j + 1)] + ([0.0] if srv else []))
                    ys.append(s)
                xp.append([1.0, b, b * lmax] + ([0.0] if srv else []))
                yp.append(r["prefill_s"])
        for bt in server_batches:
            b, lmax = bt["batch_size"], bt["prompt_max"]
            if bt.get("decode_steps", 0) > 0 and bt.get("step_ms_p50"):
                xs.append([1.0, b, b * (lmax + bt["decode_steps"] / 2), 1.0])
                ys.append(bt["step_ms_p50"] / 1e3)
            xp.append([1.0, b, b * lmax, 1.0])
            yp.append(bt["prefill_s"])

        def rel_lstsq(x, y):
            x, y = np.array(x), np.array(y)
            return np.linalg.lstsq(x / y[:, None], np.ones_like(y), rcond=None)[0]

        cs, cp = rel_lstsq(xs, ys), rel_lstsq(xp, yp)
        src = f"fit to batchbench {bb['exp_id']}/{bb['run_id']} (relative least squares)"
        if srv:
            src += (f" + server overhead from {len(server_batches)} server batches ({cs[3] * 1e3:+.2f} ms per step, "
                    f"{cp[3] * 1e3:+.1f} ms per prefill)")
            return cls(p0=float(cp[0] + cp[3]), p_seq=float(cp[1]), p_tok=float(cp[2]), s0=float(cs[0] + cs[3]),
                       s_seq=float(cs[1]), s_ctx=float(cs[2]), source=src)
        return cls(p0=float(cp[0]), p_seq=float(cp[1]), p_tok=float(cp[2]), s0=float(cs[0]), s_seq=float(cs[1]),
                   s_ctx=float(cs[2]), source=src)


class _Job:
    __slots__ = ("k", "cancelled")

    def __init__(self, k: int) -> None:
        self.k, self.cancelled = k, False


def simulate(arrivals: Sequence[float], n_in: Sequence[int], n_out: Sequence[int], policy, model: StepModel) -> dict:
    """Run the trace through ``policy`` (a fresh StaticPolicy/DynamicPolicy) on the virtual clock. Returns per-request
    ``ttft``, ``tpot`` (None for 1-token outputs), ``start`` and the batches (start, end, members)."""
    n = len(arrivals)
    ttft: list[float | None] = [None] * n
    tpot: list[float | None] = [None] * n
    start: list[float | None] = [None] * n
    batches, clock, nxt, done = [], 0.0, 0, 0
    while done < n:
        while nxt < n and arrivals[nxt] <= clock:
            policy.add(_Job(nxt), arrivals[nxt])
            nxt += 1
        b = policy.next_batch(clock)
        if b is None:
            dl = policy.next_deadline(clock)
            cands = [x for x in (dl, arrivals[nxt] if nxt < n else None) if x is not None]
            if not cands:
                raise RuntimeError("simulator stalled: nothing waiting and no arrivals left")
            new = min(cands)
            if new <= clock:  # a deadline that is due now dispatches on the next pass; guard float ties
                new = clock + 1e-9
            clock = new
            continue
        ks = [j.k for j in b]
        bsz, lmax = len(ks), max(n_in[k] for k in ks)
        d = max(n_out[k] for k in ks) - 1
        t_first = clock + model.prefill_s(bsz, lmax)
        cum, t = [t_first], t_first
        for j in range(d):
            t += model.step_s(bsz, lmax + j + 1)
            cum.append(t)
        for k in ks:
            start[k] = clock
            ttft[k] = t_first - arrivals[k]
            m = n_out[k]
            tpot[k] = (cum[m - 1] - t_first) / (m - 1) if m > 1 else None
        batches.append({"start": clock, "end": t, "members": ks})
        clock, done = t, done + bsz
    return {"ttft": ttft, "tpot": tpot, "start": start, "batches": batches}


def judge(sim: dict, slo: metrics.Slo, n_warmup: int) -> dict:
    tt = sim["ttft"][n_warmup:]
    tp = [x for x in sim["tpot"][n_warmup:] if x is not None]
    p95_ttft, p95_tpot = metrics.percentile(tt, 95), metrics.percentile(tp, 95)
    sizes = [len(b["members"]) for b in sim["batches"]]
    return {"ttft_p95_s": p95_ttft, "tpot_p95_s": p95_tpot, "ttft_p50_s": metrics.percentile(tt, 50),
            "mean_batch": statistics.mean(sizes), "max_batch_seen": max(sizes),
            "meets": metrics.slo_verdict(slo, success_rate=1.0, ttft_p95_s=p95_ttft, tpot_p95_s=p95_tpot)}


def run_trace(rows: Sequence[dict], lengths: dict[str, tuple[int, int]], policy_cfg, model: StepModel,
              slo: metrics.Slo) -> dict:
    from llmserve.backends.hf_batched import make_policy

    arr = [r["t_offset_s"] for r in rows]
    n_in = [lengths[r["sample_id"]][0] for r in rows]
    n_out = [lengths[r["sample_id"]][1] for r in rows]
    sim = simulate(arr, n_in, n_out, make_policy(policy_cfg), model)
    return judge(sim, slo, metrics.warmup_count(len(rows)))


def capacity(lengths, manifest, msha, policy_cfg, model: StepModel, slo: metrics.Slo, *, n: int = 265,
             seed: int = 1, lo: float = 0.005, rel_tol: float = 0.02, max_rate: float = 50.0) -> dict:
    """Largest λ meeting ``slo`` (predicted): geometric scan ×1.25 from ``lo`` to the first failure, then bisection to
    hi/lo − 1 ≤ rel_tol. Batching is not guaranteed monotone in λ, so every probe is returned."""
    from llmserve.workload import traces

    probes = {}

    def ok(rate):
        rows = traces.make_trace(manifest, msha, "text", rate, n, seed)[1]
        res = run_trace(rows, lengths, policy_cfg, model, slo)
        probes[rate] = res
        return res["meets"]

    if not ok(lo):
        return {"capacity_rps": None, "capacity_users": None, "note": f"fails at the lowest rate {lo}",
                "probes": probes}
    a = lo
    b = a * 1.25
    while ok(b):
        a, b = b, b * 1.25
        if b > max_rate:
            return {"capacity_rps": a, "capacity_users": 10 * a, "note": "no failure up to max_rate", "probes": probes}
    while b / a - 1 > rel_tol:
        m = (a * b) ** 0.5
        a, b = (m, b) if ok(m) else (a, m)
    return {"capacity_rps": a, "capacity_users": 10 * a, "bracket_rps": [a, b], "probes": probes}


# --- inputs from results/ --------------------------------------------------------------------------------------------

_REQ_DONE = re.compile(r"^req done: .*?n_in (\d+), n_new (\d+)")


def lengths_from_svc(exp_dir: Path) -> dict[str, tuple[int, int]]:
    """sample_id → (median n_in, median n_out) over the baseline's back-to-back runs. The one-at-a-time server logs
    one ``req done`` line per request in service order, which for back-to-back runs is the send order."""
    from llmserve.analysis import aggregate

    acc: dict[str, list[tuple[int, int]]] = {}
    for rd in aggregate.run_dirs(exp_dir):
        recs = sorted(aggregate.load_requests(rd), key=lambda r: r["t_send_ns"])
        done = [m for m in (_REQ_DONE.match(x) for x in (rd / "server.log").read_text(errors="replace").splitlines())
                if m]
        if len(done) != len(recs):
            raise ValueError(f"{rd}: {len(done)} 'req done' lines vs {len(recs)} records")
        for r, m in zip(recs, done, strict=True):
            if r.get("status") == "ok":
                acc.setdefault(r["sample_id"], []).append((int(m.group(1)), int(m.group(2))))
    return {s: (int(statistics.median(a for a, _ in v)), int(statistics.median(b for _, b in v)))
            for s, v in acc.items()}


def baseline_medians(exp_dir: Path) -> dict:
    """Median TTFT and TPOT over the baseline's measured back-to-back requests (client-side)."""
    from llmserve.analysis import aggregate

    ttft, tpot = [], []
    for rd in aggregate.run_dirs(exp_dir):
        for r in aggregate.load_requests(rd):
            if r.get("warmup") or r.get("status") != "ok":
                continue
            ttft.append(metrics.ttft_s(r))
            t = metrics.tpot_s(r)
            if t is not None:
                tpot.append(t)
    return {"ttft_s": statistics.median(ttft), "tpot_s": statistics.median(tpot), "n": len(ttft)}


def parse_policy(s: str):
    """``static:B:timeout_ms`` or ``dynamic:max_batch:max_wait_ms``."""
    from llmserve.config import BatchPolicyDynamic, BatchPolicyStatic

    kind, a, b = s.split(":")
    if kind == "static":
        return BatchPolicyStatic(kind="static", batch_size=int(a), timeout_ms=float(b))
    return BatchPolicyDynamic(kind="dynamic", max_batch=int(a), max_wait_ms=float(b))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=".")
    ap.add_argument("--svc", default="results/p3-baseline-svc", help="baseline back-to-back runs (lengths, B=1)")
    ap.add_argument("--batchbench", help="batchbench run dir: fit the step model to it")
    ap.add_argument("--server-runs", help="O1 experiment dir (e.g. results/p4-o1-bringup): add its server batches "
                                          "to the fit (server overhead per step; needs --batchbench)")
    ap.add_argument("--roofs", help="roofs run dir: roofline step model (when no --batchbench)")
    ap.add_argument("--weight-bytes", type=float)
    ap.add_argument("--n-params", type=float)
    ap.add_argument("--kv-bytes-per-token", type=float)
    ap.add_argument("--policy", nargs="+", required=True, help="static:B:timeout_ms | dynamic:max_batch:max_wait_ms")
    ap.add_argument("--n", type=int, default=265)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", help="write the predictions as JSON here")
    a = ap.parse_args(argv)
    root = Path(a.root)
    from llmserve.analysis import roofline
    from llmserve.workload import fleurs

    svc = root / a.svc
    lengths = lengths_from_svc(svc)
    if a.batchbench:
        from llmserve.analysis import aggregate, figures

        sb = [b for rd in aggregate.run_dirs(root / a.server_runs) for b in figures.server_batches(rd)] \
            if a.server_runs else []
        model = StepModel.fit(json.loads((root / a.batchbench / "batchbench.json").read_text()), sb)
    else:
        if not (a.roofs and a.kv_bytes_per_token):
            ap.error("without --batchbench: --roofs and --kv-bytes-per-token (weights: from the baseline's load info)")
        from llmserve.analysis import aggregate

        load = json.loads((aggregate.run_dirs(svc)[0] / "summary.json").read_text())["backend"]["before"]["load"]
        a.weight_bytes = a.weight_bytes or load["weight_bytes"]
        a.n_params = a.n_params or load["n_params"]
        rd = root / a.roofs
        roofs = roofline.Roofs.from_json(json.loads((rd / "roofs.json").read_text()))
        base = baseline_medians(svc)
        n_in = statistics.median(v[0] for v in lengths.values())
        n_out = statistics.median(v[1] for v in lengths.values())
        model = StepModel.roofline(weight_bytes=a.weight_bytes, n_params=a.n_params,
                                   kv_bytes_per_token=a.kv_bytes_per_token, roofs=roofs, base_tpot_s=base["tpot_s"],
                                   base_ttft_s=base["ttft_s"], base_n_in=n_in, base_ctx=n_in + n_out / 2)
    mfile = fleurs.manifest_path(root, "test")
    manifest, msha = fleurs.load_manifest(mfile), fleurs.sha256_file(mfile)
    manifest = [m for m in manifest if m["sample_id"] in lengths]
    out = {"what": "PREDICTIONS from analysis/batchsim.py (not measurements)", "model": asdict(model),
           "svc": a.svc, "n": a.n, "seed": a.seed, "policies": {}}
    print(f"step model: {model.source}")
    print(f"  prefill(B, L) = {model.p0 * 1e3:.1f} + {model.p_seq * 1e3:.2f}·B + {model.p_tok * 1e6:.2f}e-3·B·L ms; "
          f"step(B, ctx) = {model.s0 * 1e3:.2f} + {model.s_seq * 1e3:.3f}·B + {model.s_ctx * 1e6:.4f}e-3·B·ctx ms")
    for ps in a.policy:
        pc = parse_policy(ps)
        res = {}
        for tier, slo in (("strict", metrics.TEXT_SLO), ("relaxed", metrics.TEXT_RELAXED_SLO)):
            c = capacity(lengths, manifest, msha, pc, model, slo, n=a.n, seed=a.seed)
            res[tier] = {k: v for k, v in c.items() if k != "probes"}
            res[tier]["probes"] = {f"{r:.5g}": v for r, v in sorted(c["probes"].items())}
        out["policies"][ps] = res
        cs, cr = res["strict"]["capacity_users"], res["relaxed"]["capacity_users"]
        print(f"{ps:>18}: predicted capacity strict {cs if cs is None else round(cs, 3)} users, "
              f"relaxed {cr if cr is None else round(cr, 3)} users")
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
