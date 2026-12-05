# P8: open deviations across all phases (P8-AC5)

Every note from `docs/verification/phase-1.md` … `phase-7.md` that was **not** fixed, with its current status.
Notes fixed in their own phase are not repeated; PROGRESS.md records each fix (the "verification" session entries).
The P8 verifier's report adds whatever P8 itself leaves open. Status as of 2026-11-15.

**Severity:** every verification report so far was PASS-WITH-NOTES, and every open note below is MINOR or INFO. No
phase has an open MAJOR or BLOCKER note.

## Resolved after their phase (by later work)

| Phase / note | Note | Resolved by |
|---|---|---|
| P1 note 2 | LLM-S token statistics from the ungated mirror | `results/workload/fleurs_en_hi_test.stats.json` uses the official `meta-llama/Llama-3.2-3B-Instruct` tokenizer at `0cb88a4` (`is_mirror: false`) |
| P1 note 3 | model and tokenizer revisions unpinned | every model config used for a reported run pins its revision (`configs/models/llm_s*.yaml`, `llm_l*.yaml`, `asr_whisper_turbo.yaml`). Only `fake.yaml` and the never-used `llm_s_fallback.yaml` are unpinned |
| P1 note 5 | `report/report.md` absent | written in P8 |
| P2 round-1 note 6 | re-run the test suite on Kaggle | P3 batch A ran it: "244 passed, 5 skipped" (`results/kaggle-logs/p3a-20261109T184326.log`) |
| P2 round-2 note 2 | P2 configs set telemetry `hz: 5` | from P3 on, every config uses 10 Hz |
| P5 note 2 | httpx → aiohttp client change without an A/B check | P6-AC0(b) A/B (`p6-ab-*`, `p6-ab2-*`); disclosed in report §11.4 |
| P5 note 5 | `hta/forward_breakdown.csv` comes from uncommitted traces | the README reproduction guide (step 3) names the trace zips; the CSVs are committed |
| P6 note 4 | capacity clocks are telemetry means, not sustained-test clocks | P7-AC0 measured the one-card waterfall with the SPEC §8.4 sustained test (`p7a-roofs`) |
| P6 note 6 | thin H7 trace overlap | P7-AC5 aligned the profiler windows (`p7c-speech-*-profile`) |
| P6 note 7 / P8 guidance | F3 row with relaxed (35) < strict (40), P5 session 1 | footnoted as an artefact of the short windows and not used (report §11.5) |
| P7 note 11 | failed run `p7b-allreduce/20261113T054756-0e7ca57`: 2.87 MB `gpu.csv` not gzipped, no index row | P8: `gpu.csv` gzipped (ARCH §3.4), index row added and marked FAILED |

## Still open (accepted or disclosed)

| Phase / note | Deviation | Why it stays | Where it is disclosed |
|---|---|---|---|
| P1 note 4 | `summary.gpu`/`summary.backend` are optional in the schema | Optional so that older and Mac runs validate. `validate_run_dir` requires `gpu` when telemetry ran, and a vLLM run needs `backend.server_facts` | `src/llmserve/schema.py` comments |
| P1 note 6, P3 note 9, P5 note 4, P6 note 5, P7 note 13 | a few commits in a phase range carry another phase's prefix (guide or scaffold commits) | Informational: git history is not rewritten | each verification report |
| P2 round-1 note 4 | 12 fake-sweep runs have `git_dirty: true` without `git_dirty_paths` | Result files are never edited; the runner records both fields since P2 | P2 verification, PROGRESS |
| P2 round-1 note 7 | the dev-model F2 curve has one uncensored point | M1, dev-only, never compared with GPU numbers | P2 verification |
| P4 note 7 (INFO) | `hta/step_breakdown.csv` of `p4-o1-dyn16-profile` was derived from profiler traces that are not committed (the student's `p4b-traces.zip`) | Traces are never committed (ARCH §3.4); the derived CSVs are. The same holds for P3's HTA CSVs (`p3a-traces.zip`) | README "Reproducing results" step 3 (trace table) |
| P3 note 1 | validation (b) ran at the v1.2 plain capacity (0.025 req/s), not the v1.3 calibrated one (0.0243) | ADR-010 decision 4: no same-card re-run | ADR-010; report §4 |
| P3 notes 2, 3 | P3 runs have no GPU UUIDs, and `summary.gpu` averages both T4s | Pre-v1.3 runs are not edited. Cards are recovered from the batch env logs (`figures.run_card`), and per-device values are recomputed from `gpu.csv` | P3 note §8; report never cites P3 `summary.gpu` |
| P3 note 4 | the (b) disclosure timeline is close | Fixed in the note (exact UTC timeline) and stated in the report | report §4 "Disclosure" |
| P3 note 7, P6 note 3, P7 notes 8, 9 | GPU-hours partly estimated from logs; P6 and P7 over budget; Kaggle account not recorded for P7 | The student confirms on the Kaggle quota page | PROGRESS status table; report §11.9 |
| P3 note 8 | Kaggle gave 2×T4 machines when T4 x1 was selected | Only device 0 was used | P3 note |
| P5 note 6 | session-1 runs with send lag > 10 ms; an open bracket | Kept, disclosed, used for no capacity | P5 note §9 |
| P6 note 2 | single-run probe points quoted as comparisons (dyn8 vs batch 1; F8 "below capacity") | SPEC §7.1 allows 1-run probes. They are labelled "1 run" in F8 and the note | P6 note §7 |
| P7 note 1 | AC3 comm share from rank 0 only: 2 runs at 1 req/s | Student accepted (2026-11-15); rank 1 never wrote a trace | P7 note §8.2; report §11.6 |
| P7 note 12 | LLM-S two-replica capacity "≥ 200 users" and efficiency "≥ 0.89" rest on one probe | The next probe was invalid (client send lag > 10 ms) | P7 note §8.6; report §8, §11.7 |
| P7 note 2 | AC5 headline split/co-located ratio crosses sessions | Stated with the in-session ≥ 3.7× and the 1 req/s anchor | report §11.2 |

## For the final verification
- The report's numbers resolve: `llmserve check-citations report/report.md` (run by `make report`).
- Every run directory under `results/` has a `runs_index.csv` row (one marked FAILED).
- `make figures` and `make report` work from a fresh clone (`docs/notes/P8-fresh-clone.log`).
