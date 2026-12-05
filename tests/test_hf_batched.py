"""O1 batching engine (P4-AC1, AC4) with the fake batch model: waste accounting, per-sequence streaming, policies
under real HTTP load (own server process, ARCH §4), head-of-line blocking, and a runner end-to-end run."""

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from llmserve import config, schema
from llmserve.backends.hf_batched import FakeBatchRunner, batch_waste
from llmserve.loadgen import client
from tests.test_loadgen import free_port

REPO = Path(__file__).resolve().parents[1]


# --- waste accounting (hand-computed) ----------------------------------------------------------------------------

def test_batch_waste_hand_computed():
    # 3 rows, prompts 10, 8, 6 tokens -> padded to 10: prefill computes 30 positions, padding 0 + 2 + 4 = 6.
    # generated 5, 2, 3 tokens (EOS included): the first comes from the prefill, so decode runs D = 5 - 1 = 4 steps
    # over 3 rows = 12 row-steps; useful = (5-1) + (2-1) + (3-1) = 7; idle = 12 - 7 = 5.
    w = batch_waste([10, 8, 6], [5, 2, 3])
    assert (w["padding_tokens"], w["decode_steps"], w["idle_slot_tokens"], w["useful_decode_tokens"]) == (6, 4, 5, 7)
    assert w["computed_prefill_tokens"] == 30 and w["computed_decode_tokens"] == 12
    assert w["waste_frac"] == pytest.approx((6 + 5) / (30 + 12))
    assert w["padding_frac_prefill"] == pytest.approx(6 / 30) and w["idle_frac_decode"] == pytest.approx(5 / 12)
    # one row: no padding, no idle slots
    assert batch_waste([7], [9])["waste_frac"] == 0.0


def test_fake_runner_rows_finish_on_their_own():
    t = config.FakeBatchTiming(prefill_ms=20, step_ms=10, output_tokens=6, length_mode="hash", output_tokens_min=2)
    r = FakeBatchRunner(t)
    msgs = [[{"role": "user", "content": f"sentence number {k}"}] for k in range(4)]
    seen, done = {}, {}
    res = r.generate(msgs, [256, 256, 256, 3], emit=lambda row, s: seen.__setitem__(row, seen.get(row, 0) + 1),
                     on_finish=lambda row, why, n: done.__setitem__(row, (why, n, time.perf_counter())))
    from llmserve.backends.fake import output_len

    nat = [output_len(t, m) for m in msgs]
    exp = [min(n, 256) for n in nat[:3]] + [min(nat[3], 3)]
    assert res["gen_lens"] == exp and [seen[k] for k in range(4)] == exp
    assert done[3][0] == ("length" if nat[3] > 3 else "stop")
    assert all(done[k][0] == "stop" for k in range(3))
    # a shorter row finishes earlier (its stream ends while the batch goes on)
    lo, hi = min(range(4), key=lambda k: exp[k]), max(range(4), key=lambda k: exp[k])
    if exp[lo] < exp[hi]:
        assert done[lo][2] < done[hi][2]
    assert len(res["step_s"]) == max(exp) - 1


# --- engine over HTTP --------------------------------------------------------------------------------------------

@pytest.fixture
def batched_server(tmp_path):
    procs = []

    def start(policy: str, fake: str):
        port = free_port()
        cfg = tmp_path / f"b{port}.yaml"
        cfg.write_text(f"name: hf_batched\nport: {port}\nmodel: configs/models/fake.yaml\ndevice: cpu\n"
                       f"policy: {policy}\nfake: {fake}\n")
        log = open(tmp_path / f"server{port}.log", "w")
        p = subprocess.Popen([sys.executable, "-m", "llmserve.cli", "serve", "--config", str(cfg)], cwd=REPO,
                             stdout=log, stderr=subprocess.STDOUT)
        procs.append(p)
        base = f"http://127.0.0.1:{port}"
        for _ in range(100):
            try:
                if httpx.get(base + "/health", timeout=0.5).status_code == 200:
                    return base, tmp_path / f"server{port}.log"
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
        raise RuntimeError("batched server did not start")

    yield start
    for p in procs:
        p.terminate()
        p.wait(timeout=10)


def send(base, offsets, texts):
    rows = [{"i": k, "t_offset_s": t, "sample_id": f"s{k}"} for k, t in enumerate(offsets)]
    bodies = {f"s{k}": {"model": "fake", "messages": [{"role": "user", "content": x}], "max_tokens": 256,
                        "temperature": 0, "stream": True} for k, x in enumerate(texts)}
    recs = client.run(base + "/v1/chat/completions", rows, bodies, n_total=len(rows), timeout_s=30)
    recs, _ = client.finalize(recs, lambda s: len(s.split()))
    return recs


def batches(log: Path) -> list[dict]:
    return [json.loads(x[6:]) for x in log.read_text().splitlines() if x.startswith("batch ")]


def test_dynamic_batch_streams_each_row_and_counts_waste(batched_server):
    base, log = batched_server("{kind: dynamic, max_batch: 4, max_wait_ms: 200}",
                               "{prefill_ms: 50, step_ms: 20, output_tokens: 12, length_mode: hash, "
                               "output_tokens_min: 3}")
    texts = [f"translate sentence {k} " + "word " * k for k in range(4)]
    recs = send(base, [0.0, 0.002, 0.004, 0.006], texts)
    assert all(r["status"] == "ok" and r["finish_reason"] == "stop" for r in recs)
    st = httpx.get(base + "/stats").json()
    assert st["batches_run"] == 1 and st["batch_size_hist"] == {"4": 1} and st["policy"]["kind"] == "dynamic"
    (b,) = batches(log)
    assert b["gen_lens"] == [r["n_out"] for r in recs]  # fake: one token per chunk, no EOS token
    assert st["padding_tokens"] == b["padding_tokens"] == 4 * max(b["prompt_lens"]) - sum(b["prompt_lens"])
    assert st["idle_slot_tokens"] == b["idle_slot_tokens"] == batch_waste(b["prompt_lens"], b["gen_lens"])[
        "idle_slot_tokens"]
    # every row gets its first token after the shared prefill; shorter rows end earlier (per-sequence streaming)
    ttft = [(r["t_first_ns"] - r["t_send_ns"]) / 1e9 for r in recs]
    assert max(ttft) < 0.2
    by_len = sorted(recs, key=lambda r: r["n_out"])
    if by_len[0]["n_out"] < by_len[-1]["n_out"]:
        assert by_len[0]["t_last_ns"] < by_len[-1]["t_last_ns"] - 10_000_000
    # server-side batch times are on the client's clock (same machine, monotonic): batch start after the last send
    assert b["t_start_ns"] >= max(r["t_send_ns"] for r in recs) - 5_000_000


def test_static_timeout_and_head_of_line_blocking(batched_server):
    # static(B=4, timeout 300 ms): a lone request waits for the timeout before its batch runs
    base, _ = batched_server("{kind: static, batch_size: 4, timeout_ms: 300}",
                             "{prefill_ms: 20, step_ms: 10, output_tokens: 3}")
    (r,) = send(base, [0.0], ["alone"])
    assert 0.30 <= (r["t_first_ns"] - r["t_send_ns"]) / 1e9 < 0.6
    # dynamic(max_wait 0): request A runs alone for 0.05 + 29 x 0.02 = 0.63 s; B arrives 0.1 s later and cannot join:
    # it waits for the whole batch (head-of-line blocking), TTFT ~ 0.53 + 0.05 s
    base2, log2 = batched_server("{kind: dynamic, max_batch: 8, max_wait_ms: 0}",
                                 "{prefill_ms: 50, step_ms: 20, output_tokens: 30}")
    a, b = send(base2, [0.0, 0.1], ["first", "second"])
    ttft_a, ttft_b = [(x["t_first_ns"] - x["t_send_ns"]) / 1e9 for x in (a, b)]
    assert ttft_a < 0.15 and 0.45 < ttft_b < 0.9
    assert [len(x["enqueue_ns"]) for x in batches(log2)] == [1, 1]


def test_runner_end_to_end_with_hf_batched(tmp_path):
    from llmserve import runner

    root = _mini_repo(tmp_path)
    exp = config.load_experiment(root / "configs" / "experiments" / "b.yaml")
    rd, s = runner.run_once(exp, repeat=0, log=lambda x: None)
    schema.validate_run_dir(rd)
    after = s["backend"]["after"]
    assert after["batches_run"] >= 1 and after["requests_done"] == 30
    assert after["computed_decode_tokens"] >= after["useful_decode_tokens"]
    assert "batch {" in (rd / "server.log").read_text()
    assert s["slo_relaxed"] is not None and json.loads((rd / "meta.json").read_text())["config"]["backend"][
        "policy"]["kind"] == "dynamic"


def _mini_repo(tmp_path):
    import shutil

    from llmserve.workload import fleurs, traces

    root = tmp_path / "repo"
    for d in ("configs/models", "configs/backends", "configs/experiments"):
        (root / d).mkdir(parents=True)
    (root / "pyproject.toml").write_text("")
    shutil.copy(REPO / "configs/prompt.yaml", root / "configs/prompt.yaml")
    shutil.copy(REPO / "configs/models/fake.yaml", root / "configs/models/fake.yaml")
    (root / "configs/backends/b.yaml").write_text(
        f"name: hf_batched\nport: {free_port()}\nmodel: configs/models/fake.yaml\ndevice: cpu\n"
        "policy: {kind: dynamic, max_batch: 8, max_wait_ms: 0}\n"
        "fake: {prefill_ms: 20, step_ms: 5, step_ms_per_seq: 0.5, output_tokens: 8, length_mode: hash, "
        "output_tokens_min: 2}\n")
    rows = [{"sample_id": f"test-{k:06d}", "fleurs_id": k, "split": "test", "en_text": f"Sentence {k}.",
             "hi_ref": f"वाक्य {k}।", "audio_path": "a.wav", "audio_seconds": 1.0, "en_words": 2} for k in range(40)]
    m = fleurs.manifest_path(root, "test")
    m.parent.mkdir(parents=True)
    m.write_bytes(fleurs.manifest_bytes(rows))
    h, body = traces.make_trace(rows, fleurs.sha256_file(m), "text", 40.0, 30, 1)
    tpath = traces.write_trace(root / "results" / "traces", h, body)
    (root / "configs/experiments/b.yaml").write_text(f"""exp_id: it-batched
phase: 4
backend: configs/backends/b.yaml
model: configs/models/fake.yaml
workload:
  mode: text
  trace: {tpath.relative_to(root)}
slo: text
repeats: 3
loadgen:
  request_timeout_s: 30
telemetry:
  enabled: true
  hz: 10
""")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"], cwd=root, check=True)
    return root


def test_hf_batched_config_rules(tmp_path):
    p = tmp_path / "b.yaml"
    p.write_text("name: hf_batched\nport: 8200\nmodel: configs/models/fake.yaml\ndevice: cpu\n"
                 "policy: {kind: static, batch_size: 8, timeout_ms: 500}\n")
    b = config.load_backend(p)
    assert b.policy.kind == "static" and b.fake is None
    p.write_text("name: hf_batched\nport: 8200\nmodel: m.yaml\ndevice: cpu\npolicy: {kind: dynamic, max_batch: 0}\n")
    with pytest.raises(config.ConfigError):
        config.load_backend(p)
