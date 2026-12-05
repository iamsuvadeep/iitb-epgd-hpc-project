"""Offline ASR lever (P6-AC4/AC5, H7): Whisper time per call against batch size B and audio length.

No server, no queue: ``WhisperEngine.transcribe`` (the exact call the ASR server makes) on B test utterances, with
the device synchronised before every clock read (ARCH 4), and the encoder timed alone with CUDA events.

- **Audio length (H7):** two fixed groups of the ``test`` manifest: the 16 *shortest* and the 16 *longest*
  utterances. Whisper pads every input to its 30 s window, so H7 predicts the same encoder time for both groups; only
  the decoder (more words → more tokens) should differ.
- **Batch size (AC5):** B ∈ ``sizes`` (default 1, 2, 4, 8, 16): the first B utterances of a group. One untimed
  warm-up call per (group, B), then ``repeats`` (≥ 3, SPEC 7.1) timed calls on the same inputs.

Derived per (group, B), median and min–max over repeats: ``compute_ms`` (the whole call: features + encoder +
decoder), ``encoder_ms``, ``encoder_ms_per_utt`` = encoder / B, ``decoder_ms`` = compute − features − encoder, and
``utt_per_s`` = B / compute. Saved as ``results/<exp_id>/<run_id>/{meta.json, asrbench.json, gpu.csv}``.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

GROUP_SIZE = 16


def _stat(vals) -> dict:
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"median": None, "min": None, "max": None}
    return {"median": statistics.median(vals), "min": min(vals), "max": max(vals)}


def groups(manifest: list[dict], k: int = GROUP_SIZE) -> dict[str, list[dict]]:
    """The k shortest and k longest utterances by audio length (ties by sample_id), deterministic."""
    rows = sorted((r for r in manifest if r.get("audio_path")), key=lambda r: (r["audio_seconds"], r["sample_id"]))
    if len(rows) < 2 * k:
        raise ValueError(f"need {2 * k} utterances with audio, have {len(rows)}")
    return {"short": rows[:k], "long": rows[-k:]}


def bench(engine, audio_groups: dict[str, list], sizes: list[int], *, repeats: int = 3, log=print) -> dict:
    """``audio_groups``: group -> decoded float32 arrays (>= max(sizes) each)."""
    from llmserve.profiling.batchbench import is_oom

    if repeats < 3:
        raise ValueError("SPEC 7.1: >= 3 repeats")
    out: dict[str, list] = {}
    for g, audios in audio_groups.items():
        pts = []
        for b in sorted(sizes):
            if b > len(audios):
                raise ValueError(f"group {g}: B={b} > {len(audios)} utterances")
            x = audios[:b]
            reps = []
            try:
                engine.transcribe(x)  # untimed warm-up for this shape
                for k in range(repeats):
                    texts, t = engine.transcribe(x)
                    dec = (t["compute_ms"] - t["features_ms"] - t["encoder_ms"]) if t.get("encoder_ms") is not None \
                        else None
                    reps.append({**t, "decoder_ms": dec, "utt_per_s": 1e3 * b / t["compute_ms"],
                                 "encoder_ms_per_utt": t["encoder_ms"] / b if t.get("encoder_ms") is not None
                                 else None, "texts": texts if k == 0 else None})
                    log(f"  {g:5s} B={b:2d} rep {k + 1}: call {t['compute_ms']:8.1f} ms, encoder "
                        f"{t['encoder_ms'] if t.get('encoder_ms') is not None else float('nan'):7.1f} ms, "
                        f"{1e3 * b / t['compute_ms']:6.2f} utt/s")
            except Exception as e:
                if not is_oom(e):
                    raise
                log(f"  {g} B={b}: out of memory; larger B skipped")
                pts.append({"batch_size": b, "oom": True, "error": f"{type(e).__name__}: {str(e)[:300]}"})
                break
            pts.append({"batch_size": b, "oom": False, "repeats": reps,
                        **{k: _stat([r.get(k) for r in reps]) for k in
                           ("compute_ms", "features_ms", "encoder_ms", "encoder_ms_per_utt", "decoder_ms",
                            "utt_per_s", "generated_tokens")}})
        out[g] = pts
    return {"groups": out, "sizes": sorted(sizes), "repeats": repeats}


def validate_asrbench_dir(run_dir) -> dict:
    from llmserve import schema

    p = Path(run_dir)
    meta = schema.validate_meta(json.loads((p / "meta.json").read_text()))
    r = json.loads((p / "asrbench.json").read_text())
    if r["run_id"] != meta.run_id:
        raise ValueError("asrbench.json run_id differs from meta.json")
    for g, pts in r["groups"].items():
        for pt in pts:
            if not pt["oom"] and len(pt["repeats"]) < 3:
                raise ValueError(f"{g} B={pt['batch_size']}: < 3 repeats (SPEC 7.1)")
    return r


def run_asrbench(root, *, asr_path: str, exp_id: str, phase: int, sizes: list[int], repeats: int = 3,
                 telemetry_hz: float = 10.0, notes: str = "", log=print) -> Path:
    import os
    import subprocess
    import sys
    from datetime import UTC, datetime

    from llmserve import config, runner
    from llmserve.asr import server as asr
    from llmserve.eval import quality
    from llmserve.telemetry import gpu
    from llmserve.workload import fleurs

    root = Path(root)
    cfg = config.load_asr(root / asr_path)
    mfile = fleurs.manifest_path(root, "test")
    gs = groups(fleurs.load_manifest(mfile))
    audio = {g: [asr.read_wav_bytes((root / r["audio_path"]).read_bytes()) for r in rows] for g, rows in gs.items()}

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
        eng = asr.build_engine(cfg, root)
        info = eng.load()
        t0 = time.perf_counter_ns()
        res = bench(eng, audio, sizes, repeats=repeats, log=log)
        t1 = time.perf_counter_ns()
    finally:
        runner.stop(tele, 10)
    end = datetime.now(UTC)
    for g, pts in res["groups"].items():  # transcript sanity per group (B = largest non-OOM, first repeat)
        ok = [p for p in pts if not p["oom"]]
        if ok:
            texts = ok[-1]["repeats"][0]["texts"]
            refs = [r["en_text"] for r in gs[g][:len(texts)]]
            ok[-1]["wer_sanity"] = quality.wer(texts, refs, quality.whisper_english_normalizer())
    dev = gpu.device_index(cfg.device)
    out = {"run_id": run_id, "exp_id": exp_id, "device": cfg.device, "load": info,
           "group_sample_ids": {g: [r["sample_id"] for r in rows] for g, rows in gs.items()},
           "group_audio_seconds": {g: [r["audio_seconds"] for r in rows] for g, rows in gs.items()}, **res,
           "gpu": gpu.summarize_csv(run_dir / "gpu.csv", t0, t1, devices=[dev] if dev else None),
           "definitions": __doc__.split("Derived")[1].split("Saved as")[0].strip()}
    mcfg = config.load_model(root / cfg.model) if cfg.model else None
    meta_cfg = {"exp_id": exp_id, "phase": phase, "kind": "asrbench", "asr": cfg.model_dump(mode="json"),
                "asr_path": asr_path, "model": mcfg.model_dump(mode="json") if mcfg else None, "sizes": sorted(sizes),
                "repeats": repeats, "telemetry": {"enabled": True, "hz": telemetry_hz}, "command": "llmserve asrbench"}
    meta = {"schema_version": 1, "run_id": run_id, "exp_id": exp_id, "repeat": 0, "git_commit": sha,
            "git_dirty": bool(dirty), "git_dirty_paths": dirty, "config_path": f"llmserve asrbench {asr_path}",
            "config": meta_cfg, "platform": runner.detect_platform(), "hardware": runner.hardware(cfg.device),
            "versions": runner.versions(),
            "models": [{"id": mcfg.id, "revision": mcfg.revision, "role": mcfg.role}] if mcfg else [],
            "trace_id": "none (offline: the 16 shortest and 16 longest test utterances)", "seed": 0,
            "start_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "end_utc": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "backend_state": {"method": "restart", "detail": "fresh `llmserve asrbench` process, no server"},
            "notes": notes or f"{repeats} timed repeats per (group, B) inside this run (SPEC 7.1)"}
    runner.write_json(run_dir / "asrbench.json", out)
    runner.write_json(run_dir / "meta.json", meta)
    runner.compress_if_large(run_dir / "gpu.csv")
    validate_asrbench_dir(run_dir)
    runner.append_index(root, {"run_id": run_id, "exp_id": exp_id, "phase": phase, "platform": meta["platform"],
                               "config": f"llmserve asrbench {asr_path}", "trace_id": "none", "git_commit": sha,
                               "start_utc": meta["start_utc"], "notes": meta["notes"]})
    log(f"asrbench -> {run_dir.relative_to(root)}")
    return run_dir
