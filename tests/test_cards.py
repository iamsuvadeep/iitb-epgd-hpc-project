"""SPEC 7.2 v1.7 / ARCH 5: every capacity is quoted with its card and that card's sustained clock from the SAME
session's sustained test (SPEC 8.4). The lookup: same GPU UUID, test within the session window (12 h, Kaggle's
session limit) of the run; the clock is the median over the session's tests (start and end)."""

import json

import pytest

from llmserve.analysis import cards


def _roofs(results, exp, run_id, start, entries):
    d = results / exp / run_id
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"run_id": run_id, "start_utc": start, "end_utc": start}))
    (d / "roofs.json").write_text(json.dumps({"run_id": run_id, "sustained": entries}))


def _e(dev, uuid, clk, tf=20.0):
    return {"device": dev, "uuid": uuid, "duration_s": 60.2, "tflops": tf, "sm_clock_mhz_p50": clk,
            "power_w_p50": 69.8, "temp_c_p50": 77, "throttle_reasons": ["sw_power_cap"]}


def _run(results, exp, run_id, start, uuid):
    d = results / exp / run_id
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"run_id": run_id, "start_utc": start,
                                             "hardware": {"backend_gpu": {"index": 0, "uuid": uuid}}}))
    (d / "summary.json").write_text("{}")
    return d


@pytest.fixture
def results(tmp_path):
    r = tmp_path / "results"
    _roofs(r, "p7a-roofs", "20261115T080000-aaaaaaa", "2026-11-15T08:00:00Z",
           [_e("cuda:0", "GPU-A", 600), _e("cuda:1", "GPU-B", 900)])
    _roofs(r, "p7a-roofs", "20261115T120000-aaaaaaa", "2026-11-15T12:00:00Z",
           [_e("cuda:0", "GPU-A", 620), _e("cuda:1", "GPU-B", 880)])
    _roofs(r, "p6b-roofs", "20261112T080000-bbbbbbb", "2026-11-12T08:00:00Z", [])  # pre-v1.7: no sustained test
    _roofs(r, "p9-roofs", "20261120T080000-ccccccc", "2026-11-20T08:00:00Z", [_e("cuda:0", "GPU-A", 1000)])
    return r


def test_session_clock_is_the_median_of_the_same_session_tests(results):
    c = cards.sustained_clock(results, "GPU-A", "2026-11-15T09:30:00Z")
    assert c["mhz"] == 610 and c["values"] == [600, 620]
    assert c["run_ids"] == ["p7a-roofs/20261115T080000-aaaaaaa", "p7a-roofs/20261115T120000-aaaaaaa"]
    assert cards.sustained_clock(results, "GPU-B", "2026-11-15T09:30:00Z")["mhz"] == 890
    # a later session on the same card is a different session: not mixed in
    assert cards.sustained_clock(results, "GPU-A", "2026-11-20T09:00:00Z")["mhz"] == 1000


def test_no_test_in_the_session_gives_none(results):
    assert cards.sustained_clock(results, "GPU-A", "2026-11-12T09:00:00Z") is None
    assert cards.sustained_clock(results, "GPU-Z", "2026-11-15T09:00:00Z") is None
    assert cards.sustained_clock(results, None, "2026-11-15T09:00:00Z") is None


def test_experiment_clock_uses_the_runs_card_and_first_start(results):
    _run(results, "p7a-x", "20261115T090000-aaaaaaa", "2026-11-15T09:00:00Z", "GPU-A")
    _run(results, "p7a-x", "20261115T091000-aaaaaaa", "2026-11-15T09:10:00Z", "GPU-A")
    uuid, c = cards.exp_sustained_clock(results, "p7a-x")
    assert uuid == "GPU-A" and c["mhz"] == 610


def test_experiment_on_two_cards_has_no_single_clock(results):
    _run(results, "p7a-y", "20261115T090000-aaaaaaa", "2026-11-15T09:00:00Z", "GPU-A")
    _run(results, "p7a-y", "20261115T091000-aaaaaaa", "2026-11-15T09:10:00Z", "GPU-B")
    assert cards.exp_sustained_clock(results, "p7a-y") == (None, None)


def test_session_table_lists_every_sustained_entry(results):
    rows = cards.sustained_table(results)
    assert len(rows) == 5
    assert {r["uuid"] for r in rows} == {"GPU-A", "GPU-B"}
    assert rows[0]["roofs_run"] == "p7a-roofs/20261115T080000-aaaaaaa"
