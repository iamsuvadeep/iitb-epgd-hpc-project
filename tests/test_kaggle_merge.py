"""Kaggle batch merge (P3-AC1): new files added, identical skipped, conflicts refused, index rows merged."""

import csv
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from llmserve import kaggle_merge

REPO = Path(__file__).resolve().parents[1]
FIX = REPO / "tests" / "fixtures" / "run_valid"


def _index(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "exp_id", "phase", "platform", "config", "trace_id",
                                          "git_commit", "start_utc", "notes"])
        w.writeheader()
        w.writerows([{"run_id": r, "exp_id": "e"} for r in rows])


def _zip(tmp_path, files: dict[str, bytes]) -> Path:
    z = tmp_path / "batch.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return z


def test_merge(tmp_path):
    root = tmp_path / "repo"
    (root / "results" / "e" / "old").mkdir(parents=True)
    (root / "results" / "e" / "old" / "x.txt").write_text("old")
    (root / "results" / "e" / "aggregate.json").write_text("{}")
    _index(root / "results" / "runs_index.csv", ["old"])
    run_id = json.loads((FIX / "meta.json").read_text())["run_id"]
    src = tmp_path / "src"
    shutil.copytree(FIX, src)
    files = {f"results/e/{run_id}/{p.name}": p.read_bytes() for p in src.iterdir()}
    files["results/e/old/x.txt"] = b"old"  # identical: skipped
    files["results/e/aggregate.json"] = b'{"new": 1}'  # regenerated file: replaced
    files["results/e/replay.json"] = b"{}"  # new: added
    idx = tmp_path / "idx.csv"
    _index(idx, ["old", run_id])
    files["results/runs_index.csv"] = idx.read_bytes()
    res = kaggle_merge.merge(_zip(tmp_path, files), root, log=lambda s: None)
    assert res["conflicts"] == [] and res["index_rows_added"] == 1
    assert res["new_run_dirs"] == [f"results/e/{run_id}"]
    assert res["skipped_identical"] == 1 and res["replaced_regenerated"] == ["results/e/aggregate.json"]
    rows = list(csv.DictReader(open(root / "results" / "runs_index.csv")))
    assert [r["run_id"] for r in rows] == ["old", run_id]
    # a second merge of the same zip changes nothing
    res2 = kaggle_merge.merge(_zip(tmp_path, files), root, log=lambda s: None)
    assert res2["added"] == 0 and res2["index_rows_added"] == 0


def test_conflict_is_not_overwritten(tmp_path):
    root = tmp_path / "repo"
    (root / "results" / "e" / "r").mkdir(parents=True)
    (root / "results" / "e" / "r" / "summary.json").write_text("local")
    res = kaggle_merge.merge(_zip(tmp_path, {"results/e/r/summary.json": b"remote"}), root, log=lambda s: None)
    assert res["conflicts"] == ["results/e/r/summary.json"]
    assert (root / "results" / "e" / "r" / "summary.json").read_text() == "local"


def test_paths_outside_results_rejected(tmp_path):
    with pytest.raises(ValueError):
        kaggle_merge.merge(_zip(tmp_path, {"src/evil.py": b"x"}), tmp_path, log=lambda s: None)


def test_batchbench_dir_uses_its_own_validator(tmp_path):
    """A batchbench run has no requests.jsonl: it is validated by validate_batchbench_dir (found in P4 batch A)."""
    meta = json.loads((FIX / "meta.json").read_text())
    rid = meta["run_id"]
    bb = {"run_id": rid, "points": [{"batch_size": 1, "oom": False, "repeats": [{}, {}, {}]}]}
    files = {f"results/bb/{rid}/meta.json": (FIX / "meta.json").read_bytes(),
             f"results/bb/{rid}/batchbench.json": json.dumps(bb).encode()}
    res = kaggle_merge.merge(_zip(tmp_path, files), tmp_path / "repo", log=lambda s: None)
    assert res["invalid"] == [] and res["new_run_dirs"] == [f"results/bb/{rid}"]
    bb["points"][0]["repeats"] = [{}]  # < 3 repeats is still caught
    res = kaggle_merge.merge(_zip(tmp_path, {f"results/bb2/{rid}/meta.json": files[f"results/bb/{rid}/meta.json"],
                                             f"results/bb2/{rid}/batchbench.json": json.dumps(bb).encode()}),
                             tmp_path / "repo", log=lambda s: None)
    assert len(res["invalid"]) == 1 and "3 repeats" in res["invalid"][0]
