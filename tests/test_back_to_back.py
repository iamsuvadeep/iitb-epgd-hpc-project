"""Service-time mode `loadgen.mode: back_to_back` (P3-AC7b, SPEC §7.5 step 1, ARCH §4 exception)."""

import json
import subprocess

import httpx
import pytest

from llmserve import cli, config, schema
from llmserve.analysis import aggregate
from llmserve.loadgen import client
from llmserve.workload import fleurs, traces
from tests.test_loadgen import BODY, bodies, fake_server, trace  # noqa: F401 (fixture)
from tests.test_runner import repo  # noqa: F401 (fixture)

B2B = {"mode": "back_to_back", "warmup_split": "dev", "warmup_n": 20, "warmup_seed": 1}


# --- config ----------------------------------------------------------------------------------------------------

def test_back_to_back_needs_its_warmup_fields():
    assert config.LoadgenConfig(**B2B).mode == "back_to_back"
    with pytest.raises(ValueError, match="warmup"):
        config.LoadgenConfig(mode="back_to_back")
    with pytest.raises(ValueError, match="back_to_back only"):
        config.LoadgenConfig(warmup_n=20)  # open loop must not carry service-time fields
    with pytest.raises(ValueError, match="early stop"):
        config.LoadgenConfig(**B2B, early_stop_ttft_s=5.0)


# --- warm-up selection -----------------------------------------------------------------------------------------

def test_warmup_samples_exclude_few_shot_and_are_seeded():
    dev = [{"sample_id": f"dev-{k:06d}", "fleurs_id": 1000 + k} for k in range(30)]
    a = traces.warmup_sample_ids(dev, {1000, 1005}, 20, 1)
    assert len(a) == len(set(a)) == 20
    assert "dev-000000" not in a and "dev-000005" not in a
    assert a == traces.warmup_sample_ids(dev, {1000, 1005}, 20, 1)  # deterministic
    assert a != traces.warmup_sample_ids(dev, {1000, 1005}, 20, 2)
    with pytest.raises(ValueError):
        traces.warmup_sample_ids(dev, {1000, 1005}, 29, 1)  # only 28 eligible


# --- the client never has two requests in flight -------------------------------------------------------------

def test_back_to_back_never_overlaps(fake_server):  # noqa: F811
    base = fake_server(prefill_ms=5, per_token_ms=2, output_tokens=4)
    rows = [{**r, "warmup": r["i"] < 3} for r in trace(rate=1000, n=15)]  # rate is irrelevant here
    recs = client.run_back_to_back(base + "/v1/chat/completions", rows, bodies(rows), timeout_s=10)
    assert all(r["status"] == "ok" for r in recs) and [r["warmup"] for r in recs] == [r["warmup"] for r in rows]
    # client side: each send happens after the previous response fully arrived
    for a, b in zip(recs, recs[1:], strict=False):
        assert b["t_send_ns"] >= a["t_last_ns"]
    # server side: never more than one request queued + running
    stats = httpx.get(base + "/stats").json()
    assert stats["max_in_system"] == 1 and stats["requests_done"] == 15


def test_open_loop_control_does_overlap(fake_server):  # noqa: F811
    """Control for the test above: the same server under open-loop overload sees several requests at once."""
    base = fake_server(prefill_ms=5, per_token_ms=2, output_tokens=10)
    rows = trace(rate=1000, n=15)
    client.run(base + "/v1/chat/completions", rows, bodies(rows), timeout_s=10)
    assert httpx.get(base + "/stats").json()["max_in_system"] > 1


# --- runner end to end -------------------------------------------------------------------------------------------

def test_runner_service_time_run(repo):  # noqa: F811
    # a dev manifest that contains the two few-shot IDs of configs/prompt.yaml (1511, 1531): they must be skipped
    dev = [{"sample_id": f"dev-{k:06d}", "fleurs_id": fid, "split": "dev", "en_text": f"Dev sentence {k}.",
            "hi_ref": f"देव {k}।", "audio_path": "a.wav", "audio_seconds": 1.0, "en_words": 3}
           for k, fid in enumerate([1511, 1531] + list(range(2000, 2030)))]
    fleurs.manifest_path(repo, "dev").write_bytes(fleurs.manifest_bytes(dev))
    e = repo / "configs" / "experiments" / "e.yaml"
    text = e.read_text().split("sweep:")[0].replace("exp_id: it-fake", "exp_id: it-b2b")
    text = text.replace("loadgen:\n", "loadgen:\n  mode: back_to_back\n  warmup_split: dev\n  warmup_n: 20\n"
                                      "  warmup_seed: 1\n")
    e.write_text(text)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "b2b"], cwd=repo, check=True)
    assert cli.main(["run", "--config", "configs/experiments/e.yaml"]) == 0
    runs = sorted((repo / "results" / "it-b2b").iterdir())
    assert len(runs) >= 3
    for rd in runs:
        assert schema.validate_run_dir(rd) == {"requests": 50}  # 20 dev warm-up + 30 trace rows
        meta = json.loads((rd / "meta.json").read_text())
        summ = json.loads((rd / "summary.json").read_text())
        q = json.loads((rd / "quality.json").read_text())
        recs = [json.loads(x) for x in (rd / "requests.jsonl").read_text().splitlines()]
        warm = meta["config"]["loadgen"]["warmup_sample_ids"]
        assert meta["config"]["loadgen"]["mode"] == "back_to_back" and meta["offered_rps"] is None
        assert len(warm) == 20 and not {"dev-000000", "dev-000001"} & set(warm)
        assert [r["sample_id"] for r in recs[:20]] == warm and all(r["warmup"] for r in recs[:20])
        assert all(r["sample_id"].startswith("test-") and not r["warmup"] for r in recs[20:])
        assert summ["n_warmup_excluded"] == 20 and summ["n_measured"] == 30 and summ["n_ok"] == 30
        assert summ["backend"]["after"]["max_in_system"] == 1
        assert summ["cap_hit"]["rule"] == "finish_reason" and summ["output_len"]["mean"] == 5
        assert q["measured"]["n"] == 30
        for a, b in zip(recs, recs[1:], strict=False):
            assert b["t_send_ns"] >= a["t_last_ns"]
        assert aggregate.analyze_run(rd)["consistent"]  # re-derivation uses the explicit warm-up count
    agg = aggregate.aggregate_experiment(repo / "results" / "it-b2b")
    assert agg["points"][0]["mode"] == "back_to_back" and agg["points"][0]["users"] is None
