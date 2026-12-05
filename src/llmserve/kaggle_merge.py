"""Merge a Kaggle batch zip into ``results/`` (P3-AC1), on the Mac: ``make kaggle-merge ZIP=~/Downloads/p3a.zip``.

Rules (results are never hand-edited, never silently overwritten):
- A file that does not exist locally is added.
- A file that exists locally with identical bytes is skipped.
- A file that exists with different bytes is a **conflict** and is not copied, with two exceptions:
  ``results/runs_index.csv`` (merged row by row: rows whose run_id is new are appended, in the zip's order) and
  per-experiment derived files that the analysis regenerates anyway (``aggregate.json``), which are replaced.
- Every new run directory is then validated (``schema.validate_any_run_dir``: load, roofs or batchbench run).
The zip is extracted into a temporary directory first; paths outside ``results/`` are rejected.
"""

from __future__ import annotations

import csv
import io
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

REGENERATED = {"aggregate.json"}


def merge(zip_path: str | Path, root: str | Path, log=print) -> dict:
    from llmserve import schema

    root = Path(root)
    added, skipped, conflicts, replaced = [], [], [], []
    new_rows = 0
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            p = Path(name)
            if p.is_absolute() or ".." in p.parts or p.parts[0] != "results":
                raise ValueError(f"unexpected path in zip: {name}")
        z.extractall(tmp)
        src_root = Path(tmp)
        for src in sorted(p for p in (src_root / "results").rglob("*") if p.is_file()):
            rel = src.relative_to(src_root)
            dst = root / rel
            if rel == Path("results/runs_index.csv"):
                continue
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                added.append(str(rel))
            elif dst.read_bytes() == src.read_bytes():
                skipped.append(str(rel))
            elif rel.name in REGENERATED:
                shutil.copy2(src, dst)
                replaced.append(str(rel))
            else:
                conflicts.append(str(rel))
        idx_src = src_root / "results" / "runs_index.csv"
        if idx_src.exists():
            idx = root / "results" / "runs_index.csv"
            have = {r["run_id"] for r in csv.DictReader(open(idx))} if idx.exists() else set()
            rows = list(csv.DictReader(io.StringIO(idx_src.read_text())))
            fresh = [r for r in rows if r["run_id"] not in have]
            if fresh:
                with open(idx, "a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    if not have:
                        w.writeheader()
                    w.writerows(fresh)
            new_rows = len(fresh)
    run_dirs = sorted({(root / a).parent for a in added if a.endswith("/meta.json")})
    bad = []
    for rd in run_dirs:
        try:
            schema.validate_any_run_dir(rd)
        except Exception as e:
            bad.append(f"{rd.relative_to(root)}: {e}")
    res = {"added": len(added), "skipped_identical": len(skipped), "replaced_regenerated": replaced,
           "conflicts": conflicts, "index_rows_added": new_rows,
           "new_run_dirs": [str(rd.relative_to(root)) for rd in run_dirs], "invalid": bad}
    log(json.dumps(res, indent=2))
    return res


def main(argv: list[str] | None = None) -> int:
    from llmserve.config import find_root

    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("usage: python -m llmserve.kaggle_merge <batch.zip>", file=sys.stderr)
        return 2
    res = merge(args[0], find_root(Path.cwd()))
    return 1 if res["conflicts"] or res["invalid"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
