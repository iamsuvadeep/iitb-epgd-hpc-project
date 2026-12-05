# P6: points to discuss with the student and the guide (2026-11-12)

Written by the development session after batches `p6a` and `p6b` were merged (commits `783bb45`, `f367f57`, `cf249da`).
Every number cites a run, a series or an evidence file. Details are in `docs/notes/P6-speech.md` §3.2 (p6a) and §4.4
(p6b), and in `docs/analysis/P6-recheck-evidence.txt`. P6 is not yet verified, and its analysis note is not yet
written.

Each item has: what happened, why it matters, the options, my recommendation, and who decides.

---

## 1. Should P6 use more GPU time? (decision: student; budget: guide)

**What happened**
- P6 used ≈ 10.4 GPU-h of its 8 h budget: p6a ≈ 2.3 h (log 18:15–20:31 UTC, student to confirm on the quota page)
  and p6b 8 h 8 min (student). I predicted 1.5 + 3.6 h.
- The overrun has one cause. SPEC 7.1 asks for ≥ 200 measured requests per point, and the speech capacity turned out
  to be ~0.2 req/s. At that rate one run takes 15–27 min. `p6b-speech-sweep-none` alone took 3.06 h.
- The student's quota for this week is used up. The student has another Kaggle account with 30 h.

**Options**
- (a) **No more GPU in P6.** AC5 rests on the dynamic(8) measurements we have plus a justified note (item 3).
- (b) **A small re-run after the Sat 14 Nov reset**, with the fixed search (item 4): dynamic(8) and batch 1 on the
  same card, so the AC5 pair is a same-card comparison. Estimate ≈ 4–5 GPU-h (prediction).

**Recommendation:** (a). A re-run would only pin down a number that is already known to be ≈ 2 users either way.
The lever that matters is placement: ASR on its own GPU, which is P7-AC5.

**About the second account.** Kaggle's terms allow one account per person. Using a second account for extra GPU
quota could get both accounts suspended, and both hold project work. Please check the terms before using it. I have
not planned any run around it. Nothing is urgent: the quota resets Sat 14 Nov, and the PHASES window for P6 is
23–25 Nov.

---

## 2. Cross-session capacities depend on the card (decision: guide, for F3/F5 and the report)

**What happened**
- The p6a re-check of the P5 capacities under the 60 s rule (AC0c) came out at about half of every P5 value. Users at
  the strict text SLO:

  | configuration | P5 (v1.5 protocol) | p6a |
  |---|---|---|
  | FP16 | 50 | 28 |
  | + prefix caching | 100 | 56 |
  | + INT4 | 70 | 35 |
  | + chunked prefill | 180 | 90 |

  Series: `p6a-*-recheck` vs `p5b-*-sweep-strict`.
- At the capacity points, the busy SM clock was 482–563 MHz on card `GPU-f7cdccaf` vs 861–1 002 MHz on P5's
  `GPU-6326f303`. Both cards ran at the same ~65–68 W power cap and the same temperature. The bandwidth roofs agree
  (234–238 GB/s).
- p6b's card (`GPU-ad3468ad`) ran at 665–683 MHz busy. On it the same configuration reached 114 users at gmu 0.70
  (`p6b-text-coloc-recheck`).
- Ratios between configurations, each measured on one card, survive: prefix caching 2.00× vs 2.00×, chunked
  prefill 1.60× vs 1.80×, INT4/FP16 0.62 vs 0.70.

**Why it matters**
- The headline metric (users per GPU) moves by about 2× with the card Kaggle hands out.
- The effect of the 60 s window cannot be separated from the card effect, because both changed at once. The
  drift halves are flat, so the windows themselves are steady.

**Options for the report**
- (a) Report p6a as the O2/O3 capacities (as P6-AC0 says), P5 alongside with the "v1.5 protocol" label, with the
  **card and busy clock on every row**. Make "comparisons only within one session" a stated rule and a threat to
  validity.
- (b) Also normalise by busy clock. This is only an *illustration*: the clock ratio 0.48–0.63 vs the capacity ratio
  0.50–0.56 is a correlation over two cards, not a model.
- (c) Spend GPU to run both protocols on one card, to isolate the window effect.

**Recommendation:** (a), with (b) as a labelled illustration. (c) is not worth the hours.

---

## 3. Speech capacity is tiny, and the cause is GPU sharing, not queueing (for discussion; affects H7, AC4, AC5)

**What happened** (card `GPU-ad3468ad`)
- Speech capacity with ASR at batch 1 is **0.1875 req/s = 1.9 users** (`p6b-speech-sweep-none`), against **114
  users** for text on the same card. I predicted 10–20 users.
- At 0.125 req/s the ASR queue is P95 1.6 ms, so queueing is not the cause. ASR compute is:
  - ≈ 380 ms P50 / 465 ms P95 when it runs alone;
  - ≈ 820 ms / 1 110 ms when another request's LLM decode overlaps it.

  That is an ad-hoc split of `requests.jsonl`. A committed evidence script is still to do.
- vLLM and Whisper are two processes taking turns on one T4 (no MPS). Whisper's eager kernels wait behind vLLM's
  decode graphs.
- The P95 of TTFT_speech is then ≈ 1.1 s of ASR + 0.08 s of LLM TTFT, against the 1.5 s SLO. The SLO fails at
  ≈ 0.2 req/s.
- **Batching does not help at the SLO edge.** asrbench shows ≈ 147 ms of encoder time per utterance at B = 1, and
  no less per utterance up to B = 8 (compute-bound). Dynamic batching helps only beyond capacity: at 2 req/s P95 TTFT
  6.0 vs 10.0 s, 1 run each.
- **Quality is fine:** WER 5.87 %; chrF++ 41.20 for speech vs 42.88 for text.

**Points to discuss**
- **H7** says LLM decode dominates GPU *time*. That may still be true once the traces are broken down: GPU busy
  88–91 % in `p6b-speech-profile`, breakdown pending (item 6). But ASR dominates the *latency*.
  - My proposed reading: H7 is decided on GPU time, as worded.
  - The report then adds that GPU time is not what sets the speech capacity: interference in the latency path is.
  - Does the guide agree?
- **AC5** ("≥ 1 ASR-side improvement attempted and measured, or a justified note"). Dynamic(8) was attempted and
  measured. Its capacity is only bounded (< 0.25 req/s, item 4).
  - Proposal: AC5 is met by that measurement plus the note. The note says the encoder is compute-bound (batching
    can't cut its time) and that interference, not queueing, sets the edge.
  - Is that acceptable to the guide, or is a bracketed dynamic(8) capacity required? Requiring it means item 1 (b).
- **P7-AC5 (ASR and LLM-S split across 2 GPUs vs co-located)** becomes the main speech experiment, not a side
  one. Prediction, to be committed before P7 runs: with no time-slicing, ASR ≈ 380 ms P95 465 ms, so capacity is
  bounded by the ASR queue at roughly 1–2 req/s.

---

## 4. Harness gap found and fixed (information)

**What happened**
- `p6b-speech-sweep-dyn8` stopped with an open bracket [None, 0.25]. Its lowest passing point (0.25 req/s) failed
  on confirmation, and no lower rate had been probed.
- Since `8a45e03` (tests first), the search halves further, bisects and confirms again in that case.
- No earlier phase hit this branch: no earlier `sweep.json` has that note. The dyn8 result stays as measured and is
  reported as "< 0.25 req/s, unresolved; harness gap fixed afterwards".

---

## 5. F8 "low load" is above capacity (decision: guide, for AC3/F8)

**What happened**
- `p6b-speech-lowload` was planned as the low-load point at 0.5 req/s. That is 2.7× the measured capacity: P95
  TTFT_speech is 2.38–2.40 s, so the SLO fails.
- The "high load" runs (the capacity point at 0.1875 req/s) are therefore at a *lower* rate than "low load".

**Options for F8** (no GPU needed)
- (a) Zero load = `p6b-speech-svc` (back to back). Low load = the 0.125 req/s run of `p6b-speech-sweep-none`. High
  load = the 0.1875 capacity-point runs (3). Overload = `p6b-speech-lowload` (0.5 req/s, 3 runs), renamed in the
  figure.
- (b) Keep the labels as planned. Not recommended: it would mislead.

**Recommendation:** (a). The 0.125 point has 1 run, not 3, so the figure says so.

---

## 6. Profiler: the HTA breakdown fails (information; affects H7 evidence)

**What happened**
- HTA raises `TypeError … for dtype 'int16'` on all three `p6b-speech-profile` traces, on Kaggle and locally.
- The traces are saved locally from the student's `p6b-traces.zip` (gitignored).
- The profile ran at 3 req/s, which is ≈ 16× capacity (saturated, P95 TTFT ≈ 101 s). It is still valid for GPU-time
  shares, but not as a latency point.

**Plan**
- Find the cause, or compute GPU busy time per process (vLLM vs ASR) directly from the trace JSON.
- Disclose that the profile rate is far above capacity.

---

## 7. Prediction misses, for the student's learning (information)

| What I predicted | What was measured | Lesson |
|---|---|---|
| p6a: two capacities hold, two drop ~10 % | all four halved | the card's power-capped clock outweighs protocol details. P5 showed this; I underweighted it |
| co-located ASR 1.2–1.6× slower | 2.2× slower | time-slicing between processes is coarse: kernels of one process wait for the other's whole time slice |
| speech capacity ASR-queue-bound at 1–2 req/s | ≈ 0.19 req/s, bound by the service-time tail | when service time is a large fraction of the SLO, the *tail* of service time sets capacity long before the queue builds |
| p6b ≈ 3.6 GPU-h | 8.1 h | the cost of a fixed-count window scales as 1/λ: low capacity means long runs |

---

## What happens next, whatever is decided (no GPU)
1. A committed evidence script for p6b: stages, the overlap split, the asrbench table, dyn8 vs batch 1 at equal rates,
   card telemetry.
2. The H7 GPU-time breakdown from the traces (item 6).
3. Figures: F3/F5 with card and clock per row (item 2), F8 per item 5.
4. `docs/analysis/P6-speech.md`, the self-check, then the `spec-verifier`.
