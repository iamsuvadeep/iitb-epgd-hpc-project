"""Kaggle batch files (platforms/kaggle/batches/*.txt): every config they name exists and validates, and no
experiment id is measured in two batches. A batch is one Kaggle session, and sessions get different physical T4s, so
a shared id would mix cards in one experiment (a sweep tops up from earlier valid runs of its id; SPEC 7.2 v1.5)."""

import re
from pathlib import Path

import pytest

from llmserve import config

ROOT = Path(__file__).resolve().parents[1]
BATCHES = sorted((ROOT / "platforms" / "kaggle" / "batches").glob("*.txt"))
# roofs ids reused across the P3 and P4 sessions before this test existed; each roofs run dir records its own card and
# is never aggregated with another, so they are harmless and listed here (committed results keep their ids)
HISTORICAL_ROOFS = {"p3-roofs", "p4-roofs"}


def batch_lines(path: Path) -> list[str]:
    return [x.strip() for x in path.read_text().splitlines() if x.strip() and not x.strip().startswith(("#", "!"))]


def exp_ids(path: Path) -> dict[str, set[str]]:
    """kind -> experiment ids in one batch file: "measured" = run/sweep configs (a replay is computation, not a GPU
    measurement), "roofs" = roofs --exp-id."""
    out = {"measured": set(), "roofs": set()}
    for line in batch_lines(path):
        m = re.match(r"(run|sweep) --config (\S+)", line)
        if m:
            out["measured"].add(config.load_experiment(ROOT / m.group(2), root=ROOT).exp_id)
        m = re.match(r"roofs --exp-id (\S+)", line)
        if m:
            out["roofs"].add(m.group(1))
    return out


def test_there_are_batches():
    assert {"p5b.txt", "p5c.txt"} <= {p.name for p in BATCHES}


@pytest.mark.parametrize("path", BATCHES, ids=lambda p: p.name)
def test_every_config_in_a_batch_exists_and_validates(path):
    for line in batch_lines(path):
        m = re.match(r"(run|sweep) --config (\S+)", line)
        if m:
            assert (ROOT / m.group(2)).exists(), f"{path.name}: missing {m.group(2)}"
            config.load_experiment(ROOT / m.group(2), root=ROOT)  # raises on an invalid config


def test_no_experiment_id_is_measured_in_two_batches():
    seen: dict[tuple[str, str], str] = {}
    for path in BATCHES:
        for kind, ids in exp_ids(path).items():
            for e in ids:
                if kind == "roofs" and e in HISTORICAL_ROOFS:
                    continue
                assert (kind, e) not in seen, f"{e} is in both {seen[(kind, e)]} and {path.name}"
                seen[(kind, e)] = path.name
