"""P7 figures: the one-card F5 waterfall (P7-AC0, SPEC 9.3 v1.7: the card's sustained clock in the caption) and F7
(multi-GPU capacity, scaling efficiency, comm share)."""

import json

import pytest

from llmserve.analysis import figure_specs, figures
from tests.test_analysis import make_run

CARD = "GPU-3de20c73-1fea-1875-1447-9f52c15ea6c3"
OTHER = "GPU-d1f50dd3-e900-91cc-851d-52df50acdbfd"


def roofs_run(res, exp, run_id, clocks: dict[str, float]):
    rd = res / exp / run_id
    rd.mkdir(parents=True)
    (rd / "roofs.json").write_text(json.dumps({"run_id": run_id, "sustained": [
        {"device": f"cuda:{k}", "uuid": u, "sm_clock_mhz_p50": c, "tflops": 30.0, "throttle_reasons": ["sw_power_cap"]}
        for k, (u, c) in enumerate(clocks.items())]}))


def test_sustained_clocks_are_start_then_end_for_one_card(tmp_path):
    res = tmp_path / "results"
    roofs_run(res, "p7a-roofs", "20261112T231007-8b850d0", {CARD: 525.0, OTHER: 615.0})
    roofs_run(res, "p7a-roofs", "20261112T191616-8b850d0", {CARD: 585.0, OTHER: 600.0})
    assert figures.sustained_clocks(res, "p7a-roofs", CARD) == [585.0, 525.0]  # run-id (time) order
    assert figures.sustained_clocks(res, "p7a-roofs", "GPU-none") == []
    assert figures.sustained_clocks(res, "missing", CARD) == []


def test_the_one_card_f5_spec_uses_p7a_except_the_cited_o1_strict_value():
    """P7-AC0: every bar from one card in one session; O1 strict stays "censored" from P4 (cited, other card)."""
    exps = {(st["name"], tier): st[tier]["exp"] for st in figure_specs.F5_STEPS_P7
            for tier in ("strict", "relaxed", "tok")}
    off = {k: e for k, e in exps.items() if not e.startswith("p7a-")}
    assert off == {("O1 own dynamic batching", "strict"): "p4-o1-dyn16-censored"}
    assert figure_specs.F5_STEPS_P7[0]["tok"]["ref_run"].startswith("p7a-baseline-svc/")
    names = [st["name"] for st in figure_specs.F5_STEPS_P7]
    assert names[:5] == ["baseline (hf_sequential)", "O1 own dynamic batching", "O2 vLLM FP16", "+ prefix caching",
                         "+ INT4-AWQ"]


def capacity_sweep(res, exp, users, card=CARD, rid="20261113T000001-abcdef1"):
    rd = make_run(res / exp, rid, users / 10, 0.0, platform="kaggle")
    meta = json.loads((rd / "meta.json").read_text())
    meta["hardware"]["backend_gpu"] = {"index": 0, "uuid": card}
    (rd / "meta.json").write_text(json.dumps(meta))
    for f, tier in (("sweep.json", "strict"), ("sweep-relaxed.json", "relaxed")):
        (res / exp / f).write_text(json.dumps({
            "tier": tier, "capacity_rps": users / 10, "capacity_users": users,
            "bracket_users": [users, users * 1.1], "points": [{"rate_rps": users / 10, "run_ids": [rid]}]}))


def probe(res, exp, rid, rate, meets, lag_valid=True):
    """A probe of a search that never closed (no sweep.json): offered rate, SLO verdict and send-lag validity."""
    rd = make_run(res / exp, rid, rate, 0.0, platform="kaggle")
    s = json.loads((rd / "summary.json").read_text())
    s["slo"]["meets"] = meets
    s["send_lag_ms"]["valid"] = lag_valid
    (rd / "summary.json").write_text(json.dumps(s))
    meta = json.loads((rd / "meta.json").read_text())
    meta["offered_rps"] = rate
    (rd / "meta.json").write_text(json.dumps(meta))


def comm_run(res, exp, rid, shares):
    (res / exp / rid / "hta").mkdir(parents=True)
    (res / exp / rid / "hta" / "comm_share.json").write_text(json.dumps({"ranks": ["r0.pt.trace.json.gz"], "per_rank": {
        "r0.pt.trace.json.gz": {k: {"n": 10, "share_median": v, "share_of_total": v, "comm_us_median": 1.0,
                                    "span_us_median": 2.0, "all_reduces_per_forward_median": 75}
                                for k, v in shares.items()}}}))


SPEC7 = {"capacity": [
    {"group": "LLM-L", "name": "INT4, 1 GPU", "exp": "l1", "gpus": 1},
    {"group": "LLM-L", "name": "INT4, 2 replicas", "exp": "l2", "gpus": 2, "scales": "INT4, 1 GPU"},
    {"group": "LLM-L", "name": "FP16, TP=2", "exp": "tp", "gpus": 2},
    {"group": "LLM-S", "name": "best, 1 GPU", "exp": "s1", "gpus": 1},
    {"group": "LLM-S", "name": "best, 2 replicas", "exp": "s2", "gpus": 2, "scales": "best, 1 GPU"}],
    "comm": ["prof"]}


@pytest.fixture
def p7res(tmp_path):
    res = tmp_path / "results"
    capacity_sweep(res, "l1", 16.0)
    capacity_sweep(res, "l2", 32.0)
    capacity_sweep(res, "tp", 90.0)
    capacity_sweep(res, "s1", 112.5)
    probe(res, "s2", "20261113T120007-0e7ca57", 10.0, True)
    probe(res, "s2", "20261113T120243-0e7ca57", 20.0, True)
    probe(res, "s2", "20261113T120527-0e7ca57", 29.0, False, lag_valid=False)  # send-lag invalid: not evidence
    comm_run(res, "prof", "20261114T200215-8e7d14d", {"decode": 0.047, "mixed": 0.24})
    comm_run(res, "prof", "20261114T205006-8e7d14d", {"decode": 0.040, "mixed": 0.21})
    (res / "prof" / "20261114T202717-8e7d14d").mkdir()  # no trace written: no comm row
    return res


def test_f7_table_capacities_efficiency_and_an_open_lower_bound(p7res):
    t = figures.f7_table(p7res, SPEC7)
    by = {r["name"]: r for r in t["rows"]}
    assert by["FP16, TP=2"]["users"] == 90.0 and by["FP16, TP=2"]["efficiency"] is None
    assert by["INT4, 2 replicas"]["efficiency"] == pytest.approx(32.0 / (2 * 16.0))
    s2 = by["best, 2 replicas"]
    # the highest offered rate that passed the SLO with a valid send lag, × 10 s think time (SPEC 5.3)
    assert s2["lower_bound"] is True and s2["users"] == pytest.approx(200.0)
    assert s2["efficiency"] == pytest.approx(200.0 / 225.0) and s2["efficiency_is_lower_bound"] is True
    assert s2["sources"] == ["s2"] and by["INT4, 1 GPU"]["card"] == "GPU-3de20c73"
    rd = next((p7res / "l2").glob("2026*"))  # a 2-GPU run names both cards (meta hardware.backend_gpus, P7)
    meta = json.loads((rd / "meta.json").read_text())
    meta["hardware"]["backend_gpus"] = [{"index": 0, "uuid": CARD}, {"index": 1, "uuid": OTHER}]
    (rd / "meta.json").write_text(json.dumps(meta))
    assert figures.f7_table(p7res, SPEC7)["rows"][1]["card"] == "GPU-3de20c73, GPU-d1f50dd3"
    comm = {(c["run_id"], c["kind"]): c["share_median"] for c in t["comm"]}
    assert comm == {("20261114T200215-8e7d14d", "decode"): 0.047, ("20261114T200215-8e7d14d", "mixed"): 0.24,
                    ("20261114T205006-8e7d14d", "decode"): 0.040, ("20261114T205006-8e7d14d", "mixed"): 0.21}
    assert {c["rank"] for c in t["comm"]} == {"r0.pt.trace.json.gz"}


def test_f7_skips_a_missing_experiment_and_plots(p7res, tmp_path):
    assert figures.f7_table(p7res, {**SPEC7, "capacity": SPEC7["capacity"] + [
        {"group": "x", "name": "missing", "exp": "nope", "gpus": 1}]}) is None
    out = figures.plot_f7(figures.f7_table(p7res, SPEC7), "F7", tmp_path / "f7.png")
    assert out.exists() and out.stat().st_size > 0


def test_plot_f5_takes_the_one_card_footer(tmp_path):
    def mk(n, u):
        return {"name": n, "vs": None, "strict": {"users": u}, "relaxed": {"users": u}, "tok_s": u, "card": "c",
                "sources": ["e"], "tok_how": "measured at capacity"}

    t = figures.f5_table([mk("a", 1.0), mk("b", 10.0)])
    assert figures.plot_f5(t, "F5", tmp_path / "f5.png", footer="one card: sustained 585 → 525 MHz").exists()


def test_f7_carries_each_cards_sustained_clock(p7res):
    """SPEC 8.4 / P7-AC4: F7 gives both cards' sustained clocks (verifier P7 note 7)."""
    roofs_run(p7res, "roofs", "20261113T054544-0e7ca57", {CARD: 600.0, OTHER: 615.0})
    roofs_run(p7res, "roofs", "20261113T121401-0e7ca57", {CARD: 540.0, OTHER: 600.0})
    rd = next((p7res / "l2").glob("2026*"))
    meta = json.loads((rd / "meta.json").read_text())
    meta["hardware"]["backend_gpus"] = [{"index": 0, "uuid": CARD}, {"index": 1, "uuid": OTHER}]
    (rd / "meta.json").write_text(json.dumps(meta))
    t = figures.f7_table(p7res, {**SPEC7, "roofs": "roofs"})
    assert t["sustained"] == {"GPU-3de20c73": [600.0, 540.0], "GPU-d1f50dd3": [615.0, 600.0]}
    assert figures.f7_table(p7res, SPEC7)["sustained"] == {}
