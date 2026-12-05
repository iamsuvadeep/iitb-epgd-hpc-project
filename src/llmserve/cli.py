"""`llmserve` command-line entry point (ARCH §5)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DEFAULT_TOKENIZER_MODELS = ["configs/models/llm_s.yaml", "configs/models/llm_s_fallback.yaml",
                            "configs/models/dev.yaml"]


def _root() -> Path:
    from llmserve.config import find_root

    return find_root(Path.cwd())


# --- build-workload ------------------------------------------------------------------------------------------

def cmd_build_workload(args) -> int:
    from llmserve import config, prompts
    from llmserve.workload import fleurs

    root = _root()
    if args.split == fleurs.LOAD:
        return _build_load_pool(args, root)
    stats = fleurs.build(args.split, root)
    rows = fleurs.load_manifest(root / stats["manifest_path"])
    prompt = prompts.default_prompt(root)

    # Few-shot integrity: the pairs in configs/prompt.yaml must be dev rows, verbatim, and never test rows.
    by_id = {r["fleurs_id"]: r for r in rows}
    checks = []
    for p in prompt.few_shot:
        if args.split == "dev":
            r = by_id.get(p.fleurs_id)
            if r is None or (r["sample_id"], r["en_text"], r["hi_ref"]) != (p.sample_id, p.en, p.hi):
                print(f"ERROR: few-shot pair fleurs_id={p.fleurs_id} does not match the dev manifest", file=sys.stderr)
                return 1
            checks.append(f"fleurs_id {p.fleurs_id} matches dev manifest row {p.sample_id}")
        elif p.fleurs_id in by_id:
            print(f"ERROR: few-shot fleurs_id={p.fleurs_id} appears in the {args.split} split (leakage)",
                  file=sys.stderr)
            return 1
        else:
            checks.append(f"fleurs_id {p.fleurs_id} not in {args.split} split (no leakage)")
    stats["prompt"] = {
        "config": "configs/prompt.yaml",
        "config_sha256": prompts.prompt_fingerprint(prompt),
        "few_shot_fleurs_ids": [p.fleurs_id for p in prompt.few_shot],
        "few_shot_checks": checks,
    }

    if not args.no_tokens:
        stats["tokens"] = {}
        for mpath in args.tokenizer_models:
            model = config.load_model(root / mpath)
            tok, info = prompts.load_tokenizer(model)
            st = prompts.token_stats(tok, prompt, rows, dict(model.chat_template_kwargs))
            stats["tokens"][Path(mpath).stem] = {"model_config": mpath, "model_id": model.id, "tokenizer": info,
                                                 **st}
            print(f"  tokens[{Path(mpath).stem}] via {info['repo']}: shared prefix {st['shared_prefix_tokens']} "
                  f"tokens, prompt p50 {st['prompt_tokens']['p50']}")
    out = fleurs.write_stats(root, args.split, stats)

    if args.audio:
        n = fleurs.extract_audio(args.split, root, rows)
        print(f"  extracted {n} audio files to data/audio/{args.split}/")

    c = stats["counts"]
    print(f"{args.split}: {c['joined']} samples ({c['dropped']}) -> {stats['manifest_path']}")
    print(f"manifest sha256 {stats['manifest_sha256']}")
    print(f"stats -> {out.relative_to(root)}")
    return 0


def _build_load_pool(args, root: Path) -> int:
    """SPEC 4.1 v1.6 text load pool + its representativeness check (MUST). With ``--no-tokens`` (Kaggle) the check is
    not recomputed: an existing stats file for the same manifest sha keeps its check, so the committed stats stay
    byte-identical; without one the build fails (the check must pass before the pool is used)."""
    from llmserve import config, prompts
    from llmserve.workload import fleurs

    old = fleurs.stats_path(root, fleurs.LOAD)
    old_stats = json.loads(old.read_text()) if old.exists() else None
    prompt = prompts.default_prompt(root)
    stats = fleurs.build_load_pool(root, few_shot_ids={p.fleurs_id for p in prompt.few_shot})
    if args.no_tokens:
        if not old_stats or old_stats.get("manifest_sha256") != stats["manifest_sha256"] or \
                "representativeness" not in old_stats:
            print("ERROR: no committed representativeness check for this pool; build it once with tokens",
                  file=sys.stderr)
            return 1
        fleurs.write_stats(root, fleurs.LOAD, old_stats)
        stats = old_stats
    else:
        model = config.load_model(root / "configs/models/llm_s.yaml")
        tok, info = prompts.load_tokenizer(model)
        rows = fleurs.load_manifest(root / stats["manifest_path"])
        test_rows = fleurs.load_manifest(fleurs.manifest_path(root, "test"))
        kw = dict(model.chat_template_kwargs)
        pool_d = prompts.prompt_token_dist(tok, prompt, rows, kw)
        test_d = prompts.prompt_token_dist(tok, prompt, test_rows, kw)
        stats["prompt_tokens"] = {"tokenizer": info, "pool": pool_d, "test": test_d}
        stats["representativeness"] = fleurs.representativeness(pool_d, test_d)
        fleurs.write_stats(root, fleurs.LOAD, stats)
    c, rep = stats["counts"], stats["representativeness"]
    print(f"load pool: {c['total']} rows ({c['with_hi_ref']} with a test reference, {c['load_only']} load-only); "
          f"per split {json.dumps({k: v['kept'] for k, v in c['per_split'].items()})}")
    print(f"representativeness: pool mean prompt tokens {rep['pool']['mean']:.2f} vs test {rep['test']['mean']:.2f} "
          f"({100 * rep['mean_rel_diff']:+.2f} %, tolerance ±{100 * rep['tolerance_rel']:.0f} %): "
          f"{'PASS' if rep['pass'] else 'FAIL (raise a CR before using the pool, SPEC 4.1)'}")
    print(f"manifest sha256 {stats['manifest_sha256']}")
    return 0 if rep["pass"] else 2


# --- make-trace ----------------------------------------------------------------------------------------------

def cmd_make_trace(args) -> int:
    from llmserve.workload import fleurs, traces

    root = _root()
    mpath = fleurs.manifest_path(root, args.split)
    if not mpath.exists():
        print(f"ERROR: {mpath.relative_to(root)} missing; run `llmserve build-workload --split {args.split}`",
              file=sys.stderr)
        return 1
    rows = fleurs.load_manifest(mpath)
    try:
        if traces.trace_source(args.mode, args.n) != args.split:
            raise ValueError(f"n={args.n} must come from --split {traces.trace_source(args.mode, args.n)} "
                             "(SPEC 4.1 v1.6: the load pool only for text traces with n > 265)")
        header, body = traces.make_trace(rows, fleurs.sha256_file(mpath), args.mode, args.rate, args.n, args.seed)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    out = traces.write_trace(root / args.out, header, body)
    gaps = body[-1]["t_offset_s"] / len(body)
    print(f"{out.relative_to(root)}  ({args.n} requests, mean inter-arrival {gaps:.4f} s, "
          f"target {1 / args.rate:.4f} s)")
    return 0


# --- validate ------------------------------------------------------------------------------------------------

def cmd_validate(args) -> int:
    from llmserve import schema

    try:
        kind, res = schema.validate_any_run_dir(args.run_dir)
    except Exception as e:  # report every kind of failure as a validation error
        print(f"INVALID: {e}", file=sys.stderr)
        return 1
    print(f"OK: {args.run_dir} ({res['requests']} request records)" if kind == "load"
          else f"OK: {args.run_dir} ({kind} run)")
    return 0


def cmd_schema(args) -> int:
    from llmserve import schema

    print(json.dumps(schema.json_schemas(), indent=2))
    return 0


def cmd_check_config(args) -> int:
    from llmserve import config

    e = config.load_experiment(args.config)
    print(json.dumps(e.resolved(), indent=2, ensure_ascii=False))
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    from llmserve import config
    from llmserve.backends import build_engine
    from llmserve.backends.api import create_app

    root = _root()
    backend = config.load_backend(args.config)
    port = args.port or backend.port
    if isinstance(backend, config.VllmBackendConfig):  # vLLM's own server, from its own venv (ARCH 6 v1.5)
        from llmserve.backends import vllm_launcher

        if args.profile_dir:  # the runner drives vLLM's /start_profile and /stop_profile (see runner.vllm_profile)
            os.environ["VLLM_TORCH_PROFILER_DIR"] = str(args.profile_dir)
        vllm_launcher.exec_server(backend, config.load_model(root / backend.model), root, port)
        return 0  # not reached: exec replaces this process
    profile = None
    if args.profile_dir:
        profile = {"dir": args.profile_dir, "start_s": args.profile_start_s, "duration_s": args.profile_duration_s}
        print(f"profiling: window {profile['start_s']} s + {profile['duration_s']} s after the first token -> "
              f"{profile['dir']}", flush=True)
    app = create_app(build_engine(backend, root, profile))
    print(f"serving {backend.name} on http://{backend.host}:{port}", flush=True)
    # access_log off: one line per request would flood server.log at high rates and cost event-loop time.
    uvicorn.run(app, host=backend.host, port=port, log_level="info", access_log=False)
    return 0


def cmd_asr_serve(args) -> int:
    """P6: the Whisper transcription server (ARCH 3.3 /v1/audio/transcriptions)."""
    import uvicorn

    from llmserve import config
    from llmserve.asr import server as asr

    root = _root()
    cfg = config.load_asr(args.config)
    profile = None
    if args.profile_dir:
        profile = ({"dir": args.profile_dir, "mode": "remote"} if args.profile_remote else
                   {"dir": args.profile_dir, "start_s": args.profile_start_s, "duration_s": args.profile_duration_s})
    app = asr.create_app(cfg, root, profile=profile)
    port = args.port or cfg.port
    print(f"ASR {cfg.name} ({cfg.batching.kind}) on http://{cfg.host}:{port}", flush=True)
    uvicorn.run(app, host=cfg.host, port=port, log_level="info", access_log=False)
    return 0


def cmd_balancer(args) -> int:
    """P7 O4(c): the replica load balancer in front of ``--upstreams`` (base URLs)."""
    import uvicorn

    from llmserve.gateway.app import create_balancer_app

    app = create_balancer_app(args.upstreams, args.policy)
    print(f"balancer on http://{args.host}:{args.port} ({args.policy}) -> {args.upstreams}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)
    return 0


def cmd_gateway(args) -> int:
    """P6: the speech gateway for an experiment (its LLM backend, ASR server and prompt)."""
    import uvicorn

    from llmserve import config
    from llmserve.gateway.app import create_app

    exp = config.load_experiment(args.config)
    llm = f"http://{exp.backend.host}:{args.llm_port or exp.backend.port}"
    app = create_app(exp, llm_base=llm)
    sp = exp.file.speech
    print(f"gateway on http://{sp.gateway_host}:{sp.gateway_port} -> LLM {llm}, ASR {exp.asr.host}:{exp.asr.port}",
          flush=True)
    uvicorn.run(app, host=sp.gateway_host, port=sp.gateway_port, log_level="info", access_log=False)
    return 0


def cmd_asrbench(args) -> int:
    from llmserve.profiling import asrbench

    asrbench.run_asrbench(_root(), asr_path=args.config, exp_id=args.exp_id, phase=args.phase, sizes=args.sizes,
                          repeats=args.repeats)
    return 0


def cmd_run(args) -> int:
    from llmserve import config, runner

    exp = config.load_experiment(args.config)
    dirs = runner.run_experiment(exp, port=args.port, top_up=args.top_up)
    print("run directories:\n  " + "\n  ".join(str(d.relative_to(exp.root)) for d in dirs))
    return 0


def cmd_sweep(args) -> int:
    from llmserve import config, runner

    exp = config.load_experiment(args.config)
    p = (runner.run_censored_strict(exp, port=args.port) if exp.censored_strict
         else runner.run_sweep(exp, port=args.port))
    print(f"sweep -> {p.relative_to(exp.root)}")
    return 0


def cmd_roofs(args) -> int:
    from llmserve.profiling import roofs

    roofs.run_roofs(_root(), exp_id=args.exp_id, phase=args.phase, device=args.device, repeats=args.repeats,
                    copy_mib=args.copy_mib, sizes=args.sizes, notes=args.notes, sustained=args.sustained,
                    sustained_s=args.sustained_s, sustained_n=args.sustained_n)
    return 0


def cmd_allreduce(args) -> int:
    from llmserve.profiling import allreduce

    sizes = [int(x) for x in args.sizes] if args.sizes else None
    allreduce.run_allreduce(_root(), exp_id=args.exp_id, phase=args.phase, backend=args.backend, sizes=sizes,
                            iters=args.iters, repeats=args.repeats, notes=args.notes)
    return 0


def cmd_batchbench(args) -> int:
    from llmserve.profiling import batchbench

    batchbench.run_batchbench(_root(), backend_path=args.backend, exp_id=args.exp_id, phase=args.phase,
                              sizes=args.sizes, repeats=args.repeats, seed=args.seed, max_tokens=args.max_tokens,
                              notes=args.notes)
    return 0


def cmd_replay(args) -> int:
    from llmserve.analysis import replay

    p = replay.run_replay(args.config)
    print(f"replay -> {p.relative_to(_root())}")
    return 0


def cmd_analyze(args) -> int:
    """Re-derive summaries from requests.jsonl (consistency check) and write results/<exp>/aggregate.json."""
    from llmserve.analysis import aggregate
    from llmserve.profiling import trace_analysis

    root = _root()
    t = Path(args.target)
    if (t / "meta.json").exists():
        runs, exp_dir = [t], t.parent
    else:
        exp_dir = t if t.is_dir() else root / "results" / args.target
        if not exp_dir.is_dir():
            print(f"ERROR: no run dir or experiment {args.target!r}", file=sys.stderr)
            return 1
        runs = aggregate.run_dirs(exp_dir)
    bad = 0
    for rd in runs:
        a = aggregate.analyze_run(rd)
        s = a["summary"]
        print(f"{rd.name}: {'consistent' if a['consistent'] else 'MISMATCH ' + ','.join(a['diffs'])}; "
              f"P95 TTFT {s['latency']['ttft_s']['p95']}, P95 TPOT {s['latency']['tpot_s']['p95']}, "
              f"SLO {'PASS' if s['slo']['meets'] else 'FAIL'}")
        bad += not a["consistent"]
        tr = trace_analysis.analyze_run_traces(rd)
        if tr is not None:
            kb = next(iter(tr["kernel_busy"].values()))
            print(f"  traces {tr['trace_files']}: GPU busy {kb.get('busy_frac')}, HTA {tr['hta']}")
    p = aggregate.write_aggregate(exp_dir)
    print(f"aggregate -> {p.relative_to(root) if p.is_relative_to(root) else p}")
    return 1 if bad else 0


def cmd_figures(args) -> int:
    from llmserve.analysis import figures

    root = _root()
    for p in figures.make_all(root):
        print(p.relative_to(root))
    return 0


def cmd_check_citations(args) -> int:
    from llmserve.analysis import citations

    return citations.main(args.files, results=_root() / "results")


def _not_yet(phase: str):
    def run(args) -> int:
        print(f"`llmserve {args.command}` is implemented in {phase} (see the phase plan).", file=sys.stderr)
        return 2

    return run


# --- parser --------------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="llmserve", description="LLM serving capstone: workload, runs, analysis.")
    sub = ap.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser("build-workload", help="build FLEURS en->hi manifest + stats for a split")
    p.add_argument("--split", choices=["test", "dev", "load"], required=True,
                   help="load = the text load pool for traces with n > 265 (SPEC 4.1 v1.6)")
    p.add_argument("--audio", action="store_true", help="also extract the English audio (needed from P6)")
    p.add_argument("--no-tokens", action="store_true", help="skip tokenizer statistics (no tokenizer download)")
    p.add_argument("--tokenizer-models", nargs="+", default=DEFAULT_TOKENIZER_MODELS, metavar="MODEL_YAML")
    p.set_defaults(func=cmd_build_workload)

    p = sub.add_parser("make-trace", help="generate a seeded open-loop arrival trace")
    p.add_argument("--mode", choices=["text", "speech"], required=True)
    p.add_argument("--rate", type=float, required=True, help="mean arrival rate, requests/s")
    p.add_argument("--n", type=int, required=True, help="number of requests")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--split", choices=["test", "load"], default="test")
    p.add_argument("--out", default="results/traces")
    p.set_defaults(func=cmd_make_trace)

    p = sub.add_parser("serve", help="start a backend server")
    p.add_argument("--config", required=True)
    p.add_argument("--port", type=int, default=None, help="override the config's port")
    p.add_argument("--profile-dir", default=None, help="write one torch.profiler window here (SPEC 8.1)")
    p.add_argument("--profile-start-s", type=float, default=30.0, help="window start after the first token")
    p.add_argument("--profile-duration-s", type=float, default=3.0, help="window length")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("asr-serve", help="start the Whisper ASR server (P6)")
    p.add_argument("--config", required=True, help="configs/backends/asr_*.yaml")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--profile-dir", default=None)
    p.add_argument("--profile-start-s", type=float, default=30.0)
    p.add_argument("--profile-duration-s", type=float, default=3.0)
    p.add_argument("--profile-remote", action="store_true",
                   help="P7: the window is opened/closed by POST /start_profile and /stop_profile (runner-aligned)")
    p.set_defaults(func=cmd_asr_serve)

    p = sub.add_parser("balancer", help="start the replica load balancer (P7 O4c)")
    p.add_argument("--upstreams", nargs="+", required=True, help="replica base URLs, e.g. http://127.0.0.1:8141")
    p.add_argument("--policy", choices=["least_outstanding", "round_robin"], default="least_outstanding")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.set_defaults(func=cmd_balancer)

    p = sub.add_parser("gateway", help="start the speech gateway of a speech-mode experiment (P6)")
    p.add_argument("--config", required=True, help="the speech experiment's YAML")
    p.add_argument("--llm-port", type=int, default=None, help="override the LLM backend port")
    p.set_defaults(func=cmd_gateway)

    p = sub.add_parser("asrbench", help="offline Whisper lever: time per call vs batch size and audio length (P6)")
    p.add_argument("--config", required=True, help="configs/backends/asr_*.yaml")
    p.add_argument("--exp-id", required=True)
    p.add_argument("--phase", type=int, default=6)
    p.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    p.add_argument("--repeats", type=int, default=3)
    p.set_defaults(func=cmd_asrbench)

    p = sub.add_parser("run", help="run an experiment (all repeats) -> results/<exp>/<run_id>/")
    p.add_argument("--config", required=True)
    p.add_argument("--port", type=int, default=None, help="override the backend port")
    p.add_argument("--top-up", action="store_true",
                   help="count earlier valid runs of this experiment on the same trace; only add missing repeats")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("sweep", help="capacity search (SPEC 7.3; tier strict|relaxed) or the censored "
                       "strict test (censored_strict: true) -> results/<exp>/sweep.json")
    p.add_argument("--config", required=True)
    p.add_argument("--port", type=int, default=None, help="override the backend port")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("replay", help="trace-replay capacity for one-at-a-time backends (SPEC 7.5) -> replay.json")
    p.add_argument("--config", required=True, help="replay config (config.ReplayFile)")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("roofs", help="memory-bandwidth + FP16 matmul microbenchmarks -> results/<exp>/<run_id>/")
    p.add_argument("--exp-id", default="p3-roofs")
    p.add_argument("--phase", type=int, default=3)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--copy-mib", type=int, default=None, help="copy/read tensor size (default 1024 on cuda)")
    p.add_argument("--sizes", type=int, nargs="+", default=None, help="square matmul sizes (default 2048 4096 8192)")
    p.add_argument("--sustained", action="store_true",
                   help="v1.7 (SPEC 8.4): also >= 60 s of n=8192 FP16 matmul on every visible GPU")
    p.add_argument("--sustained-s", type=float, default=60.0, help="sustained test length per GPU (>= 60 on cuda)")
    p.add_argument("--sustained-n", type=int, default=8192)
    p.add_argument("--notes", default="")
    p.set_defaults(func=cmd_roofs)

    p = sub.add_parser("allreduce", help="P7-AC1: topology + all-reduce microbenchmark on every visible GPU (NCCL)")
    p.add_argument("--exp-id", default="p7-allreduce")
    p.add_argument("--phase", type=int, default=7)
    p.add_argument("--backend", choices=["nccl", "gloo"], default="nccl")
    p.add_argument("--sizes", nargs="+", default=None, help="message sizes in bytes (default 8 KiB .. 64 MiB, x2)")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--notes", default="")
    p.set_defaults(func=cmd_allreduce)

    p = sub.add_parser("batchbench", help="offline batch-size lever (P4-AC2): decode step time and tokens/s vs B "
                                          "-> results/<exp>/<run_id>/batchbench.json")
    p.add_argument("--backend", required=True, help="hf_batched backend config (model, device, attention kernel)")
    p.add_argument("--exp-id", default="p4-batchbench")
    p.add_argument("--phase", type=int, default=4)
    p.add_argument("--sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=1, help="seed of the test-sample order (first B samples per batch)")
    p.add_argument("--max-tokens", type=int, default=256, help="SPEC 4.3: 256 (natural length, EOS respected)")
    p.add_argument("--notes", default="")
    p.set_defaults(func=cmd_batchbench)

    p = sub.add_parser("analyze", help="re-derive summaries + aggregate an experiment; HTA on profiled runs")
    p.add_argument("target", help="run_dir, experiment dir, or exp_id")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("figures", help="all figures from results/ only -> report/figures/")
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("check-citations", help="P8: every run/experiment ID cited in the files exists under "
                       "results/ and in runs_index.csv")
    p.add_argument("files", nargs="+")
    p.set_defaults(func=cmd_check_citations)

    p = sub.add_parser("validate", help="validate a run directory against the result schemas")
    p.add_argument("run_dir")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("schema", help="print the JSON Schemas of all result files")
    p.set_defaults(func=cmd_schema)

    p = sub.add_parser("check-config", help="load + validate an experiment config, print it resolved")
    p.add_argument("config")
    p.set_defaults(func=cmd_check_config)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
