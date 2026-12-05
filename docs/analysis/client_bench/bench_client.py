# ruff: noqa
"""Ad-hoc load-generator benchmark (P5, no run ID: a diagnostic, not a result). Starts a vLLM-like burst SSE server
(burst_server.py: one engine step every STEP ms sends one chunk to every active stream) and replays a seeded
open-loop trace through ``llmserve.loadgen.client.run``, printing send lag, event-loop stalls and client CPU per
chunk.

    W=1 .venv/bin/python docs/analysis/client_bench/bench_client.py PORT RATE_RPS N STEP_MS     # W = client workers
"""
import asyncio, json, sys, time, subprocess, statistics, cProfile, pstats
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3] / "src"))
import numpy as np
from llmserve.loadgen import client
if __name__ == '__main__':
    port, rate, n, step = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    prof = len(sys.argv) > 5
    rng = np.random.default_rng(1)
    t = np.cumsum(rng.exponential(1 / rate, n))
    rows = [{"i": i, "t_offset_s": float(t[i]), "sample_id": f"s{i}"} for i in range(n)]
    bodies = {r["sample_id"]: {"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 256, "temperature": 0, "stream": True} for r in rows}
    srv = subprocess.Popen([sys.executable, str(__import__("pathlib").Path(__file__).with_name("burst_server.py")), str(port), step])
    time.sleep(2)
    diag = {}
    c0 = time.process_time()
    if prof:
        pr = cProfile.Profile(); pr.enable()
    recs = client.run(f"http://127.0.0.1:{port}/v1/chat/completions", rows, bodies, n_total=n, diag=diag, workers=int(__import__("os").environ.get("W","1")))
    if prof:
        pr.disable(); pstats.Stats(pr).sort_stats("tottime").print_stats(14)
    cpu = time.process_time() - c0
    srv.terminate(); print([r["error"] for r in recs][:2])
    lag = np.array([(r["t_send_ns"] - r["t_sched_ns"]) / 1e6 for r in recs if r["t_send_ns"]])
    nchunks = sum(len(r["chunk_times_ns"]) for r in recs)
    print(f"rate {rate} step {step} ms: send lag p50 {np.percentile(lag,50):.2f} p99 {np.percentile(lag,99):.2f} max {lag.max():.2f} ms; stalls>5ms {diag['loop_stalls_over_5ms']} max {diag['max_stall_ms']} ms; client cpu {cpu:.1f} s for {nchunks} chunks = {1e6*cpu/nchunks:.0f} us/chunk")
