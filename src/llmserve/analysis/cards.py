"""Which card, at which sustained clock (SPEC 7.2 v1.7, SPEC 8.4, ARCH 5).

Every Kaggle T4 measured so far runs at its software power cap under load. At the same ~70 W, the busy SM clocks of
different cards differ by up to 2x, and the best LLM-S configuration's capacity follows the clock. So an absolute
capacity means little without its card, and its card means little without a clock measured the same way on every
card. The sustained card test (``llmserve roofs --sustained``) gives that clock: ≥ 60 s of n = 8192 FP16 matmul on
every visible GPU at the start and end of each session.

Lookup rule: a run's card is its backend GPU's UUID (``meta.json → hardware.backend_gpu``). Its clock is the median of
``sm_clock_mhz_p50`` over the sustained tests of that UUID that started within ``SESSION_H`` hours of the run (Kaggle
sessions last ≤ 12 h; a card handed out again in a later session is another session, with its own tests).
Sessions before v1.7 have no sustained test: the lookup returns None, and figures fall back to the runs' busy clock
(telemetry mean over the measured window), labelled as such.
"""

from __future__ import annotations

import json
import statistics
from datetime import UTC, datetime
from pathlib import Path

SESSION_H = 12.0


def _t(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def sustained_table(results: Path) -> list[dict]:
    """One row per sustained entry in every committed ``roofs.json``, oldest first."""
    rows = []
    for rf in sorted(Path(results).glob("*/*/roofs.json")):
        r = json.loads(rf.read_text())
        if not r.get("sustained"):
            continue
        meta = json.loads((rf.parent / "meta.json").read_text())
        for e in r["sustained"]:
            rows.append({"roofs_run": f"{rf.parent.parent.name}/{rf.parent.name}", "start_utc": meta["start_utc"],
                         **{k: e.get(k) for k in ("device", "uuid", "duration_s", "tflops", "sm_clock_mhz_p50",
                                                  "power_w_p50", "temp_c_p50", "throttle_reasons")}})
    rows.sort(key=lambda x: (x["start_utc"], x["roofs_run"], str(x["device"])))
    return rows


def sustained_clock(results: Path, uuid: str | None, at_utc: str, *, table: list[dict] | None = None) -> dict | None:
    """The sustained clock of card ``uuid`` in the session of a run that started at ``at_utc``; None if that
    session has no sustained test of the card."""
    if not uuid:
        return None
    t = _t(at_utc)
    rows = [r for r in (table if table is not None else sustained_table(results))
            if r["uuid"] == uuid and r["sm_clock_mhz_p50"] is not None
            and abs((_t(r["start_utc"]) - t).total_seconds()) <= SESSION_H * 3600]
    if not rows:
        return None
    vals = [r["sm_clock_mhz_p50"] for r in rows]
    return {"uuid": uuid, "mhz": statistics.median(vals), "values": vals,
            "tflops": [r["tflops"] for r in rows], "run_ids": [r["roofs_run"] for r in rows],
            "rule": f"median sm_clock_mhz_p50 over this card's sustained tests within {SESSION_H:g} h (SPEC 8.4)"}


def exp_sustained_clock(results: Path, exp: str, run_ids: list[str] | None = None) -> tuple[str | None, dict | None]:
    """(card UUID, sustained clock) of an experiment's runs (only ``run_ids`` if given). (None, None) when the runs
    used more than one card or the card is unknown."""
    from llmserve.analysis import aggregate, figures

    rds = [rd for rd in aggregate.run_dirs(Path(results) / exp) if run_ids is None or rd.name in set(run_ids)]
    uuids = {figures.run_card(Path(results), rd) for rd in rds}
    if len(uuids) != 1 or None in uuids:
        return None, None
    uuid = uuids.pop()
    first = min(json.loads((rd / "meta.json").read_text())["start_utc"] for rd in rds)
    return uuid, sustained_clock(results, uuid, first)
