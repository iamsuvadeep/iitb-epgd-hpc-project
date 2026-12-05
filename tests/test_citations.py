"""P8-AC2/AC4: every run or experiment ID a document cites exists under results/ and in runs_index.csv."""

import csv

from llmserve.analysis import citations

RUN_A = "20261112T191829-8b850d0"
RUN_B = "20261113T054756-0e7ca57"


def make_results(tmp_path, runs: dict[str, list[str]], indexed: set[str], derived: tuple[str, ...] = ()):
    res = tmp_path / "results"
    for exp, ids in runs.items():
        for r in ids:
            (res / exp / r).mkdir(parents=True)
    for exp in derived:  # experiment-level output only (e.g. replay.json), no run dirs
        (res / exp).mkdir(parents=True)
        (res / exp / "replay.json").write_text("{}")
    with open(res / "runs_index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "exp_id", "phase", "platform", "config", "trace_id", "git_commit", "start_utc", "notes"])
        for exp, ids in runs.items():
            for r in ids:
                if r in indexed:
                    w.writerow([r, exp, 7, "kaggle", "", "", "", "", ""])
    return res


def test_extracts_run_ids_and_experiment_ids_but_not_file_names_or_percentiles():
    text = (f"capacity 113.8 users (`p7a-fp16pc-chk-recheck`, run `{RUN_A}`); P95 TTFT; see "
            "`docs/analysis/P7-multigpu.md`, `p7_multigpu.py`, p6-discussion.md and `p3-baseline-replay/replay.json`")
    c = citations.extract(text)
    assert c.runs == {RUN_A}
    assert c.exps == {"p7a-fp16pc-chk-recheck", "p3-baseline-replay"}


def test_all_citations_resolve(tmp_path):
    res = make_results(tmp_path, {"p7a-fp16-recheck": [RUN_A]}, {RUN_A}, derived=("p7a-baseline-replay",))
    rep = citations.check(f"`p7a-fp16-recheck/{RUN_A}` and `p7a-baseline-replay`", res)
    assert rep.ok, rep.problems
    assert rep.n_runs == 1 and rep.n_exps == 2


def test_missing_run_dir_unknown_experiment_and_unindexed_run_are_problems(tmp_path):
    res = make_results(tmp_path, {"p7b-allreduce": [RUN_B]}, indexed=set())
    rep = citations.check(f"`{RUN_B}`, `{RUN_A}`, `p6-nothing-here`, `p7b-allreduce`", res)
    assert not rep.ok
    msgs = "\n".join(rep.problems)
    assert f"run {RUN_A}: no run directory" in msgs
    assert f"run {RUN_B}: not in runs_index.csv" in msgs
    assert "experiment p6-nothing-here: no directory" in msgs
    assert "experiment p7b-allreduce: no row in runs_index.csv" in msgs


def test_derived_experiment_without_run_dirs_needs_no_index_row(tmp_path):
    res = make_results(tmp_path, {}, set(), derived=("p4-baseline-replay",))
    assert citations.check("`p4-baseline-replay`", res).ok


def test_cli_exit_code(tmp_path, capsys):
    res = make_results(tmp_path, {"p7a-fp16-recheck": [RUN_A]}, {RUN_A})
    doc = tmp_path / "r.md"
    doc.write_text(f"`{RUN_A}`")
    assert citations.main([str(doc)], results=res) == 0
    doc.write_text(f"`{RUN_B}`")
    assert citations.main([str(doc)], results=res) == 1
    assert "no run directory" in capsys.readouterr().out


def test_wildcard_cites_an_experiment_pattern_anywhere_in_the_id(tmp_path):
    """P8 verifier note 1: a ``*`` inside an ID (``p7a-*-recheck``) is a glob, like a trailing one."""
    res = make_results(tmp_path, {"p5b-fp16-sweep-strict": [RUN_A], "p7a-fp16-recheck": [RUN_B]}, {RUN_A, RUN_B})
    text = "`p5b-fp16-sweep-*`, `p5b-*-sweep-strict`, `p7a-*-recheck`"
    assert citations.extract(text).globs == {"p5b-fp16-sweep-*", "p5b-*-sweep-strict", "p7a-*-recheck"}
    rep = citations.check(text, res)
    assert rep.ok, rep.problems
    assert rep.n_exps == 3
    bad = citations.check("`p5b-int4-sweep-*` and `p6a-*-recheck`", res).problems
    assert bad == [f"experiment pattern p5b-int4-sweep-*: no directory under {res}",
                   f"experiment pattern p6a-*-recheck: no directory under {res}"]


def test_markdown_emphasis_around_an_id_is_not_part_of_it(tmp_path):
    """P8 round-2 note 1: ``**p7a-fp16**`` cites ``p7a-fp16`` (missing), not the pattern ``p7a-fp16**``."""
    res = make_results(tmp_path, {"p7a-fp16-recheck": [RUN_A]}, {RUN_A})
    c = citations.extract("**p7a-fp16** and *p7a-fp16-recheck* and **`p7a-*-recheck`**")
    assert c.exps == {"p7a-fp16", "p7a-fp16-recheck"}
    assert c.globs == {"p7a-*-recheck"}
    assert citations.check("**p7a-fp16**", res).problems == [f"experiment p7a-fp16: no directory under {res}"]
    assert citations.check("*p7a-fp16-recheck* and **p7a-*-recheck**", res).ok
