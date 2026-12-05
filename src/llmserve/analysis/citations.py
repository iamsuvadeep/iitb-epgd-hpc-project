"""Citation check for the report (P8-AC2, P8-AC4; SPEC 7.4): every run ID and experiment ID a document cites must
exist under ``results/``, and every cited run must be listed in ``results/runs_index.csv``.

- A **run ID** is ``<UTC yyyymmddThhmmss>-<short git sha>`` (ARCH 3.4).
- An **experiment ID** is a results directory name such as ``p7a-fp16pc-chk-recheck`` (phase prefix ``p<N>[a-e]``).
  Tokens that end in a file extension (``P7-multigpu.md``, ``p6b-traces.zip``) are file names, not citations. A
  ``*`` anywhere in an ID (``p5b-fp16-sweep-*``, ``p7a-*-recheck``) makes it a glob pattern: at least one experiment
  directory must match it. A glob ``*`` follows a hyphen; other trailing ``*`` are markdown emphasis (``**id**``).
- An experiment that holds run directories must have at least one ``runs_index.csv`` row. An experiment with only
  experiment-level output (``replay.json`` of a trace replay) is derived from other runs and needs no row.

This checks that citations resolve. Whether every number in the text carries a citation is a reading task.
"""

from __future__ import annotations

import csv
import fnmatch
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

RUN_RE = re.compile(r"\b\d{8}T\d{6}-[0-9a-f]{7}\b")
EXP_RE = re.compile(r"(?<![\w/.\-])p[1-8][a-e]?-[a-z0-9*][a-z0-9.\-*]*[a-z0-9*]")
FILE_EXT = re.compile(r"\.(md|py|txt|json|png|csv|zip|log|yaml|yml|jsonl|gz|html|pdf)$")


@dataclass
class Cited:
    runs: set[str] = field(default_factory=set)
    exps: set[str] = field(default_factory=set)
    globs: set[str] = field(default_factory=set)


@dataclass
class Report:
    problems: list[str]
    n_runs: int
    n_exps: int

    @property
    def ok(self) -> bool:
        return not self.problems


def extract(text: str) -> Cited:
    c = Cited(runs=set(RUN_RE.findall(text)))
    for m in EXP_RE.finditer(text):
        tok = m.group(0)
        while tok.endswith("*") and not tok.endswith("-*"):  # markdown emphasis (**id**, *id*), not a glob
            tok = tok[:-1]
        if FILE_EXT.search(tok) or RUN_RE.search(tok):
            continue
        if "*" in tok:
            c.globs.add(tok)
        else:
            c.exps.add(tok)
    return c


def _index(results: Path) -> tuple[set[str], set[str]]:
    p = results / "runs_index.csv"
    if not p.exists():
        return set(), set()
    with open(p, newline="") as f:
        rows = list(csv.DictReader(f))
    return {r["run_id"] for r in rows}, {r["exp_id"] for r in rows}


def check(text: str, results: Path) -> Report:
    c = extract(text)
    idx_runs, idx_exps = _index(results)
    run_dirs = {p.name for p in results.glob("*/*") if p.is_dir() and RUN_RE.fullmatch(p.name)}
    problems = []
    for r in sorted(c.runs):
        if r not in run_dirs:
            problems.append(f"run {r}: no run directory under {results}")
        elif r not in idx_runs:
            problems.append(f"run {r}: not in runs_index.csv")
    for e in sorted(c.exps):
        d = results / e
        if not d.is_dir():
            problems.append(f"experiment {e}: no directory under {results}")
        elif any(p.is_dir() and RUN_RE.fullmatch(p.name) for p in d.iterdir()) and e not in idx_exps:
            problems.append(f"experiment {e}: no row in runs_index.csv")
    for pat in sorted(c.globs):
        if not any(d.is_dir() and fnmatch.fnmatchcase(d.name, pat) for d in results.iterdir()):
            problems.append(f"experiment pattern {pat}: no directory under {results}")
    return Report(problems, len(c.runs), len(c.exps) + len(c.globs))


def main(paths: list[str], results: Path | None = None) -> int:
    results = results or Path("results")
    bad = 0
    for p in paths:
        rep = check(Path(p).read_text(encoding="utf-8"), results)
        print(f"{p}: {rep.n_runs} run IDs, {rep.n_exps} experiment IDs cited; "
              f"{'all resolve' if rep.ok else f'{len(rep.problems)} problems'}")
        for msg in rep.problems:
            print(f"  {msg}")
        bad += not rep.ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
