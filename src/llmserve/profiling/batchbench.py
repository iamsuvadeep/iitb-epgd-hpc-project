"""Offline batch-size lever (P4-AC2, H2): decode step time and output tokens/s against batch size B.

No server and no queue: the same decode loop the O1 server uses (``HfBatchRunner.generate``) runs one batch of B
test prompts to completion, with the device synchronised before every clock read (ARCH §4). Each B runs ``repeats``
times (SPEC §7.1: ≥ 3) on the **same** B samples (the first B of a seeded permutation of the test manifest, so the
sets are nested and greedy outputs are identical across repeats: repeats measure timing noise only). One untimed
warm-up batch per B comes first (kernel selection per shape, allocator). Natural output length, ``max_new_tokens`` =
256, no ``ignore_eos`` (SPEC §4.3). B grows until the device runs out of memory; the OOM is recorded, not hidden.

Per repeat it records the shapes that a roofline prediction needs (padded prompt length, decode steps), the prefill
time, every decode step time, and the peak device memory. Derived (per B, median and min–max over repeats):
- ``step_full_ms``: median decode step time while **every** row is still active (steps before the shortest row
  finishes): the clean "one step for B sequences" time of H2;
- ``step_all_ms``: median over all decode steps (finished rows still computed);
- ``decode_tok_s`` = B / step_full: tokens per second the decode loop computes at batch B;
- ``useful_tok_s`` = Σ generated tokens / (prefill + decode time): output tokens per second of the whole batch,
  counting only tokens a request asked for (idle slots of finished rows and padding are not output);
- ``waste``: padding and idle slots (``hf_batched.batch_waste``).
Saved as ``results/<exp_id>/<run_id>/{meta.json, batchbench.json, gpu.csv}``.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path


def _stat(vals: list[float]) -> dict:
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"median": None, "min": None, "max": None}
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals)}


def is_oom(e: BaseException) -> bool:
    return "out of memory" in str(e).lower() or type(e).__name__ == "OutOfMemoryError"


def kv_bytes_per_token(model) -> int | None:
    """K and V of every layer for one token: layers × 2 × kv_heads × head_dim × bytes per element."""
    try:
        c = model.config
        head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        kv_heads = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
        return int(c.num_hidden_layers * 2 * kv_heads * head_dim * next(model.parameters()).element_size())
    except Exception:
        return None


def one_repeat(runner, msgs: list, max_tokens: int, mem=None) -> dict:
    from llmserve.backends.hf_batched import batch_waste

    if mem:
        mem("reset")
    res = runner.generate(msgs, [max_tokens] * len(msgs), sync_steps=True)
    b, gen = len(msgs), res["gen_lens"]
    n_full = max(min(gen) - 1, 0)  # decode steps during which every row was still active
    steps = res["step_s"]
    decode_s = sum(steps)
    w = batch_waste(res["prompt_lens"], gen)
    full = steps[:n_full]
    return {"batch_size": b, "prompt_lens": res["prompt_lens"], "gen_lens": gen, "finish": res["finish"],
            "prompt_max": w["prompt_max"], "decode_steps": len(steps), "full_steps": n_full,
            "prefill_s": res["prefill_s"], "decode_s": decode_s, "step_s": steps,
            "step_full_ms": 1e3 * statistics.median(full) if full else None,
            "step_all_ms": 1e3 * statistics.median(steps) if steps else None,
            "decode_tok_s": b / statistics.median(full) if full else None,
            "useful_tok_s": sum(gen) / (res["prefill_s"] + decode_s),
            "computed_tok_s": b * (len(steps) + 1) / (res["prefill_s"] + decode_s),
            "peak_mem_mb": mem("peak") if mem else None, "waste": w}


def bench(runner, sample_msgs: list, sizes: list[int], *, repeats: int = 3, max_tokens: int = 256,
          warmup_tokens: int = 8, mem=None, log=print) -> dict:
    """Run the lever. ``sample_msgs``: chat messages of the seeded sample order (needs >= max(sizes) entries)."""
    if repeats < 3:
        raise ValueError("SPEC 7.1: >= 3 repeats")
    if max(sizes) > len(sample_msgs):
        raise ValueError(f"need {max(sizes)} samples, have {len(sample_msgs)}")
    points, oom_at = [], None
    for b in sorted(sizes):
        msgs = sample_msgs[:b]
        reps = []
        try:
            runner.generate(msgs, [warmup_tokens] * b, sync_steps=True)  # untimed warm-up for this shape
            for k in range(repeats):
                r = one_repeat(runner, msgs, max_tokens, mem)
                reps.append(r)
                log(f"  B={b:3d} rep {k + 1}: prefill {r['prefill_s'] * 1e3:7.1f} ms, step(full) "
                    f"{r['step_full_ms'] or float('nan'):6.2f} ms, steps {r['decode_steps']}, useful "
                    f"{r['useful_tok_s']:7.1f} tok/s, peak {r['peak_mem_mb'] or 0:.0f} MB")
        except Exception as e:
            if not is_oom(e):
                raise
            oom_at = b
            log(f"  B={b}: out of memory ({type(e).__name__}); larger batch sizes skipped")
            if mem:
                mem("empty")
            points.append({"batch_size": b, "oom": True, "error": f"{type(e).__name__}: {str(e)[:300]}",
                           "repeats": reps})
            break
        points.append({"batch_size": b, "oom": False, "repeats": reps,
                       **{k: _stat([r[k] for r in reps]) for k in ("prefill_s", "step_full_ms", "step_all_ms",
                                                                   "decode_tok_s", "useful_tok_s",
                                                                   "computed_tok_s", "peak_mem_mb")},
                       "waste_frac": reps[0]["waste"]["waste_frac"], "decode_steps": reps[0]["decode_steps"],
                       "full_steps": reps[0]["full_steps"], "prompt_max": reps[0]["prompt_max"],
                       "gen_lens": reps[0]["gen_lens"],
                       # compares the per-row output *lengths* only (token ids are not kept); the name predates
                       # this comment and stays for committed results (P4 verifier note 2)
                       "outputs_identical_across_repeats": all(r["gen_lens"] == reps[0]["gen_lens"] for r in reps)})
    ok = [p for p in points if not p["oom"]]
    base = next((p for p in ok if p["batch_size"] == 1), None)
    for p in ok:
        if base:
            p["speedup_decode_vs_b1"] = p["decode_tok_s"]["median"] / base["decode_tok_s"]["median"] \
                if p["decode_tok_s"]["median"] and base["decode_tok_s"]["median"] else None
            p["speedup_useful_vs_b1"] = p["useful_tok_s"]["median"] / base["useful_tok_s"]["median"]
            p["step_full_ratio_vs_b1"] = p["step_full_ms"]["median"] / base["step_full_ms"]["median"] \
                if p["step_full_ms"]["median"] and base["step_full_ms"]["median"] else None
    return {"points": points, "oom_at": oom_at, "sizes_requested": sorted(sizes), "repeats": repeats,
            "max_tokens": max_tokens}


def validate_batchbench_dir(run_dir) -> dict:
    from llmserve import schema

    p = Path(run_dir)
    meta = schema.validate_meta(json.loads((p / "meta.json").read_text()))
    r = json.loads((p / "batchbench.json").read_text())
    if r["run_id"] != meta.run_id:
        raise ValueError("batchbench.json run_id differs from meta.json")
    for pt in r["points"]:
        if not pt["oom"] and len(pt["repeats"]) < 3:
            raise ValueError(f"B={pt['batch_size']}: < 3 repeats (SPEC 7.1)")
    return r


def run_batchbench(root, *, backend_path: str, exp_id: str, phase: int, sizes: list[int], repeats: int = 3,
                   seed: int = 1, max_tokens: int = 256, telemetry_hz: float = 10.0, notes: str = "",
                   log=print) -> Path:
    """Load the backend's model once, run ``bench`` with telemetry, save the run directory."""
    import os
    import subprocess
    import sys
    from datetime import UTC, datetime

    from llmserve import config, prompts, runner
    from llmserve.backends.hf_batched import FakeBatchRunner, HfBatchRunner
    from llmserve.telemetry import gpu
    from llmserve.workload import fleurs, traces

    root = Path(root)
    backend = config.load_backend(root / backend_path)
    if backend.name != "hf_batched":
        raise ValueError("batchbench needs an hf_batched backend config (its model, device and attention kernel)")
    mcfg = config.load_model(root / backend.model)
    prompt = prompts.default_prompt(root)
    mfile = fleurs.manifest_path(root, "test")
    manifest = fleurs.load_manifest(mfile)
    order = traces.make_trace(manifest, fleurs.sha256_file(mfile), "text", 1.0, max(sizes), seed)[1]
    by_id = {m["sample_id"]: m for m in manifest}
    sample_ids = [r["sample_id"] for r in order]
    msgs = [prompts.build_messages(by_id[s]["en_text"], prompt) for s in sample_ids]

    sha, dirty = runner.git_info(root)
    exp_dir = root / "results" / exp_id
    run_id = runner.new_run_id(sha, exp_dir)
    run_dir = exp_dir / run_id
    run_dir.mkdir(parents=True)
    start = datetime.now(UTC)
    tele = subprocess.Popen([sys.executable, "-m", "llmserve.telemetry.gpu", "--out", str(run_dir / "gpu.csv"),
                             "--hz", str(telemetry_hz), "--pid", str(os.getpid())], cwd=root,
                            stdout=subprocess.DEVNULL)
    try:
        r = FakeBatchRunner(backend.fake) if backend.fake is not None else HfBatchRunner(backend, mcfg)
        info = dict(r.load())
        mem = None
        if backend.device == "cuda":
            import torch

            def mem(op):
                if op == "reset":
                    torch.cuda.reset_peak_memory_stats()
                elif op == "peak":
                    return torch.cuda.max_memory_allocated() / 2**20
                elif op == "empty":
                    torch.cuda.empty_cache()
        model = getattr(r, "model", None)
        t0 = time.perf_counter_ns()
        res = bench(r, msgs, sizes, repeats=repeats, max_tokens=max_tokens, mem=mem, log=log)
        t1 = time.perf_counter_ns()
    finally:
        runner.stop(tele, 10)
    end = datetime.now(UTC)
    dev = gpu.device_index(backend.device)
    out = {"run_id": run_id, "exp_id": exp_id, "device": backend.device, "model": mcfg.id,
           "weight_bytes": info.get("weight_bytes"), "n_params": info.get("n_params"),
           "kv_bytes_per_token": kv_bytes_per_token(model) if model is not None else None,
           "attn_implementation": backend.attn_implementation, "sample_ids": sample_ids, "seed": seed, **res,
           "gpu": gpu.summarize_csv(run_dir / "gpu.csv", t0, t1, devices=[dev] if dev else None),
           "definitions": __doc__.split("Derived")[1].split("Saved as")[0].strip()}
    cfg = {"exp_id": exp_id, "phase": phase, "kind": "batchbench", "backend": backend.model_dump(mode="json"),
           "backend_path": backend_path, "model": mcfg.model_dump(mode="json"), "sizes": sorted(sizes),
           "repeats": repeats, "seed": seed, "max_tokens": max_tokens, "prompt": "configs/prompt.yaml",
           "telemetry": {"enabled": True, "hz": telemetry_hz}, "command": "llmserve batchbench"}
    meta = {"schema_version": 1, "run_id": run_id, "exp_id": exp_id, "repeat": 0, "git_commit": sha,
            "git_dirty": bool(dirty), "git_dirty_paths": dirty, "config_path": "llmserve batchbench (CLI arguments)",
            "config": cfg, "platform": runner.detect_platform(), "hardware": runner.hardware(backend.device),
            "versions": runner.versions(),
            "models": [{"id": mcfg.id, "revision": mcfg.revision, "role": mcfg.role}],
            "trace_id": f"none (offline batches: first B of the seeded test permutation, seed {seed})", "seed": seed,
            "start_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end_utc": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "backend_state": {"method": "restart", "detail": "fresh `llmserve batchbench` process; no server, no "
                                                             "cache carried between batches"},
            "notes": notes or f"{repeats} timed repeats per batch size inside this run (SPEC 7.1)"}
    runner.write_json(run_dir / "batchbench.json", out)
    runner.write_json(run_dir / "meta.json", meta)
    runner.compress_if_large(run_dir / "gpu.csv")
    validate_batchbench_dir(run_dir)
    runner.append_index(root, {"run_id": run_id, "exp_id": exp_id, "phase": phase, "platform": meta["platform"],
                               "config": f"llmserve batchbench {backend_path}", "trace_id": "none",
                               "git_commit": sha, "start_utc": meta["start_utc"], "notes": meta["notes"]})
    log(f"batchbench -> {run_dir.relative_to(root)} (OOM at B={res['oom_at']})" if res["oom_at"] else
        f"batchbench -> {run_dir.relative_to(root)}")
    return run_dir
