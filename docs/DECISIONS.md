# DECISIONS (architecture decision records)

**Protected file.** Decisions made by the student and the guide session. Development sessions propose new ones
through change requests (`docs/change-requests/`). Format: context → decision → consequences.

## ADR-001 (2026-11-09): LLM serving is the core; speech is a layer; no TTS
- **Context:** the capstone topic is LLM inference/serving. A full speech-to-speech cascade spends most effort on
  audio plumbing that earns no marks, and risks reading as "an AI application".
- **Decision:**
  - Text-mode LLM serving is MUST.
  - Whisper ASR + gateway is SHOULD.
  - Text-to-speech is WON'T.
- **Consequences:** every phase until P5 produces results that stand alone.

## ADR-002 (2026-11-09): English → Hindi on FLEURS
- **Context:** Whisper can translate X→English on its own, which makes an LLM translator hard to justify.
- **Decision:** English → Hindi, a direction Whisper cannot produce. The LLM is therefore necessary.
- **Consequences:**
  - FLEURS gives aligned English audio and Hindi references (joined by `id`).
  - Llama 3.x officially supports Hindi.

## ADR-003 (2026-11-09): Kaggle T4 is the GPU platform; M1 for development only
- **Context:** no budget. Google Cloud and Azure free trials don't allow GPU VMs (Google needs an upgrade to paid
  plus quota approval; Azure free/student subscriptions are ineligible for GPU quota). M1 optimisations don't carry
  over to CUDA (no vLLM, PagedAttention or CUDA kernels).
- **Decision:**
  - All reported GPU numbers come from Kaggle (1× or 2× T4).
  - The M1 is for development, tests, the harness and figures.
- **Consequences:**
  - FP16 only (no bf16/FP8).
  - Limited GPU-hours per week.
  - 1-GPU and 2-GPU results share identical hardware (a clean comparison).

## ADR-004 (2026-11-09): Headline metric is users per GPU at a latency SLO, under open-loop load
- **Context:** closed-loop "N users wait, then send again" load hides queueing delay. Raw tokens/s ignores latency.
- **Decision:**
  - Open-loop Poisson arrivals from saved, seeded traces.
  - Capacity = max users (λ = N/10 s) meeting P95 TTFT/TPOT SLOs.
  - Text SLO: 1.0 s / 100 ms. Speech SLO: 1.5 s / 100 ms.
- **Consequences:** capacity sweeps cost GPU time, so the protocol allows single-run probe points.

## ADR-005 (2026-11-09): One HTTP API (OpenAI-compatible streaming) for every backend
- **Decision:** the baseline, our batcher and vLLM all serve `/v1/chat/completions` with SSE streaming. A single
  client measures all of them.
- **Consequences:** HTTP/JSON overhead is included in every configuration equally. It is part of "serving".

## ADR-006 (2026-11-09): Implement O1 batching ourselves; use vLLM for O2
- **Context:** "I installed vLLM" is not an HPC contribution.
- **Decision:** we write static/dynamic request batching on `transformers`. vLLM supplies continuous batching +
  PagedAttention as the state-of-the-art comparison, and its gap to our batcher is explained with profiling.

## ADR-007 (2026-11-09): Protected specification files and phase verification
- **Decision:**
  - `CLAUDE.md`, `docs/{SPEC,ARCHITECTURE,PHASES,DECISIONS}.md` and `.claude/**` are editable only by the student
    and the guide session.
  - Enforced by permission deny rules, a PreToolUse guard hook and a sha256 lock checked at session start and by the
    verifier.
  - Each phase ends with an independent `spec-verifier` agent report in `docs/verification/`.

## ADR-008 (2026-11-09): No repeated prompts per trace; fresh backend state per run (spec v1.1)
- **Context:** the P1 guide review found the problem. FLEURS en→hi `test` has only 265 joined sentences, and
  ARCH §3.2 v1.0 sampled with replacement:
  - ~32 % of requests would repeat in a 220-request trace;
  - the committed 120-request P1 trace has 17 repeats.

  vLLM's automatic prefix caching reuses every full 16-token block of a repeated prompt, so repeats make prefill
  nearly free and inflate O2/H4 results. Server state carried across the 3 repeats would do the same.
- **Decision:**
  - Traces are seeded permutations, without replacement, with `n` ≤ manifest size (265 for text mode).
  - Every run, including each repeat, starts from fresh backend state: restart, or a prefix-cache reset that has
    been confirmed.
- **Consequences:**
  - A trace holds at most 265 requests. That still gives ≥ 200 measured after warm-up.
  - Prefix-caching gains are attributable to the shared few-shot prefix alone.
  - P2 gets P2-AC10. The P1 trace generator and example trace must change in P2. P1's verdict stands (it met spec
    v1.0).

## ADR-009 (2026-11-09): Output-length guard; trace-replay capacity for the sequential baseline (spec v1.2)
- **Context:** found in the guide's P2 review.
  - **Runaway outputs:** in all 4 P2 dev-baseline runs (`results/p2-dev-baseline/*`), 17 of 50 measured outputs
    reached the 256-token cap, and the one inspected was a repetition loop. Neither `finish_reason` nor output
    length was recorded. A configuration that loops more inflates output tokens/s while doing less useful work.
    Under the Llama tokenizer, 0 of 265 `test` references exceed the cap (`results/workload/fleurs_en_hi_test.stats.json`).
  - **Sweep cost:** the guide's prediction (an M/G/1 simulation; a prediction, not a measurement) puts the
    sequential baseline's capacity at the 1 s P95 TTFT SLO near 0.02–0.04 req/s (0.2–0.4 users). It assumes 30–50 ms
    per token, reference-like output lengths (median 63 tokens) and about 0.12 s of prefill. At those rates a real
    sweep needs about 2 GPU-hours per passing point. That is over 10 GPU-hours for the baseline alone, against
    P3's 6.
- **Decision:**
  - Record `finish_reason`, output length and cap-hit rate on every run. The P3 baseline is the reference.
    Comparisons that deviate from it beyond the SPEC §5.4 threshold lead with requests/s and explain the deviation.
  - For one-at-a-time backends only, derive capacity by trace replay (Lindley recursion on measured per-sample
    service times). It is valid only after two real validation runs agree within ±20 %. Otherwise, fall back to a
    real sweep.
- **Consequences:**
  - P3 adds P3-AC7 (plumbing, tested on the fake backend), and P3-AC3/AC4/AC6 change. U8 applies from P3 on.
  - **Estimated P3 GPU use:**

    | Item | GPU time |
    |---|---|
    | low-load runs (3 × ≈ 23 min) | ≈ 1.2 h |
    | service-time runs (3 × ≈ 12 min) | ≈ 0.6 h |
    | validation run at λ* | ≈ 1.3 h |
    | roofs, profiling and setup | ≈ 1 h |
    | **total** | **≈ 4 h**, within the 6 h budget |

  - The baseline capacity is reported as "trace-replay, validated", not "measured". The report can teach the
    queueing argument directly.
  - Batched backends (P4+) keep real sweeps. Their capacity is high, so each point takes minutes.

## ADR-010 (2026-11-10): Idle-start calibration and 3-part validation for replay capacity; GPU identity (spec v1.3, CR-001)
- **Context** (CR-001, `docs/analysis/P3-baseline-evidence.txt`):
  - **The check:** validation (b) of the baseline replay failed. Predicted P95 TTFT was 0.617 s, measured 0.887 s
    (run `p3-baseline-validation/20261109T212127-0e2c0cc`).
  - **The queue model is not the cause.** Replaying the run with its own service times gives 0.888 s, and the same
    6 requests queue.
  - **The inputs are biased.** Back-to-back service times keep the GPU's clocks high. In open-loop runs, requests
    that arrive at an idle GPU (585 MHz) take about +35 ms to the first token and decode 1–3 % slower. This held on
    both cards and in all 4 real runs.
  - **It isn't hindsight.** The mechanism was documented from the (a) runs in commit `020aab6` (02:59) before the
    (b) results arrived (`9aa6177`, 04:55).
  - **The cards differ.** Batch B ran on a different physical T4: busy SM clock 735 vs 1125–1170 MHz, sustained
    matmul 21.6 vs 24.2 TFLOP/s.
  - **The check is fragile.** At ρ ≈ 7 % only about 6 of 100 requests queue, so P95 TTFT is very sensitive (20-seed
    spread 0.15–1.25 s at the capacity rate). The capacity itself is stable: 0.233–0.251 req/s across input choices.
    A real sweep would cost about 14 GPU-h (prediction) against about 1.6 GPU-h left in P3.
- **Decision:** accept CR-001, modified:
  1. State-dependent calibration from the idle-start requests of (a) only; queued requests are uncalibrated.
  2. Validation in three parts:
     - (i) structure check (MUST; near-identity, confirms FIFO/one-server);
     - (ii) end-to-end check of (b);
     - (iii) capacity three ways.

     If (ii) fails but (iii) agrees within ±10 %, report the capacity with its range and disclose the failure.
  3. GPU UUIDs in every run, with cross-card disclosure; throttle telemetry is SHOULD.
  4. No same-card re-run.
- **Consequences:**
  - No new GPU time for P3-AC3(c). Code changes are confined to `llmserve replay`, the runner metadata and
    telemetry.
  - The baseline capacity is reported as about 0.24 users per T4 (exact value from the regenerated `replay.json`)
    with its range.
  - The report must disclose that calibration was introduced after the uncalibrated check failed.
  - P4+ comparisons across sessions name the cards and their roofs.

## ADR-011 (2026-11-10): Relaxed SLO tier; censored strict result for request-level batching (spec v1.4)
- **Context:** found in the guide's P3 review.
  - **P3 result:** strict capacity 0.0243 req/s (0.24 users), from `results/p3-baseline-replay/replay.json`. The
    service time is 2.77 s on average.
  - **Guide prediction for O1** (a rough simulation, not a measurement; assumes step time ≈ 39 ms + 1.5 ms per extra
    sequence, prefill ≈ 0.05 + 0.06·B s, and P3-like output lengths). A batch runs until its longest output finishes
    (~5 s), so a request arriving mid-batch waits for it. P95 TTFT at 0.05 req/s comes out at ~1.8–2.0 s for every
    max batch size from 4 to 32, so strict capacity stays ≈ the baseline's. Meanwhile saturation throughput rises
    ~6–12× (0.23 → ~1.3–2.8 req/s), and P95 TTFT stays at ~3–4 s at 0.2–0.4 req/s, where the baseline explodes.
  - **Cost:** P4-AC3 v1.0 asked for strict-SLO sweeps of ≥ 2 settings near 0.03 req/s, at ~2 GPU-h per passing
    point. Trace replay doesn't apply to a batching server.
- **Decision:**
  1. Add a relaxed text SLO tier (P95 TTFT ≤ 5 s, P95 TPOT ≤ 100 ms). Every text configuration reports both
     capacities, and strict stays the headline.
  2. For request-level batchers, allow a censored strict result: if the median of 3 runs on `text-r0.05-n70-s1`
     fails the strict SLO, report "< 0.05 req/s".
  3. The baseline's relaxed capacity comes from the §7.5 replay plus its own (b) validation run.
  4. Wording fixes to §7.5: the (iii) range check applies in every outcome, and the exact disclosure timeline.
- **Consequences:**
  - P4-AC3 is rewritten. Relaxed sweeps run at ~0.1–0.8 req/s (~10–40 min per point), and the censored test costs
    ~70 GPU-min. P4 should fit its 8 GPU-h.
  - The P4 story becomes "throughput up several times, interactive capacity unchanged". That is a measured
    confirmation of H3's head-of-line mechanism, and it sets up P5.
  - **Risk:** a relaxed tier must not be used to inflate the headline. The report shows both tiers side by side.

## ADR-012 (2026-11-10): Separate vLLM venv; same-session ablation pairs; fair vLLM settings; replay variant (iv) (spec v1.5)
- **Context:** found in the guide's P4 review.
  - **Stack conflict:** the vLLM probe passed on the T4 with LLM-S, but only with vllm 0.7.3 + torch
    2.5.1+cu124 + transformers 4.49.0 (`results/kaggle-logs/vllm-probe-20261110T064948.txt`). The measurement stack
    uses cu121 and transformers 4.57.6, and ARCH §6 v1.0 put vLLM into that same file.
  - **The probe ran eager:** it used `enforce_eager=True`. P4 measured 5–8 ms per step of CPU launch overhead in
    eager PyTorch, which CUDA graphs remove.
  - **Card variance:** three different T4s so far, with busy SM clocks of 615–1125 MHz under the same 70 W cap. P5's
    ablations (prefix caching, INT4) may move capacity by amounts comparable to the card spread.
  - **Replay blind spot:** the P4 baseline relaxed check failed by −24.6 %, while the (iii) range was 1.1 %. (iii)
    corrects only idle-start requests, so it can't see a card that is slower overall. The P4 note's own sensitivity
    run gives 1.23 users against 1.36.
- **Decision:**
  1. vLLM runs from its own pinned venv (`requirements/vllm.txt`), as the server process only. The client and
     analysis stay in the main venv, so the measurement path is unchanged.
  2. Single-change ablations run in one Kaggle session, or use an anchor point re-measured in the second session.
  3. Measured vLLM runs use CUDA graphs and pure greedy decoding. Eager mode is allowed only as a labelled ablation.
  4. Replay variant (iv): when (ii) fails, scale every service time by the check run's overall median slowdown, and
     include it in the ±10 % range.
- **Consequences:**
  - P5-AC1/2/3/5 are reworded.
  - The P4 baseline replay gains (iv) at no GPU cost. Its relaxed capacity is reported as a range (≈ 1.23–1.38
    users, from the P4 note; the exact value comes from the regenerated `replay.json`).
  - The O1 vs baseline relaxed gain is quoted as a range (≈ 4.4–4.9×).
  - P5 sessions must be planned so that the paired runs fit in one ≤ 12 h session.

## ADR-013 (2026-11-11): 60 s steady-state window; text load pool; P5 re-check; best LLM-S configuration (spec v1.6)
- **Context:** found in the guide's P5 review (`docs/analysis/P5-engine-quant.md` §9.1, evidence "finite-horizon
  check").
  - **The windows are too short.** Sweep traces had 225 requests, because ADR-008 allows no repeats and `test` has
    265 samples. At the vLLM capacities (5–20 req/s) that gives measured windows of ~11–45 s.
  - **The server never reaches steady state.** In every bracket run the second half's P95 TPOT exceeds the first
    half's: by 0.4–12.7 ms for FP16 configurations, and by 10.9–38.4 ms for INT4.
  - **The headline sits on the edge.** The best configuration's capacity point (18 req/s) has second-half P95 TPOT
    of 99.1 / 101.5 / 103.1 ms against the 100 ms SLO. The P5 note itself says "≥ 160 users robust, 180 by
    protocol".
  - **The client changed without a check.** The load generator moved from httpx to aiohttp mid-P5, with no A/B
    check between the two (verifier P5 deviation 2).
- **Decision:**
  1. Every GPU sweep point needs ≥ 60 s of measured send times.
  2. Traces longer than 265 come from a text load pool. The pool is every unique FLEURS `en_us` sentence of
     train/dev/test minus the few-shot IDs, text only, and must pass a ±10 % prompt-length representativeness check.
     Quality stays on `test` references.
  3. Re-check the four P5 vLLM capacities under the rule in one Kaggle session (P6-AC0c). The re-checked values
     become the reported ones, with the P5 values shown alongside.
  4. Run a client A/B check on the M1 (P6-AC0b).
  5. The best LLM-S configuration is vLLM FP16 + prefix caching + chunked prefill (512), as the P5 note recommended.
- **Consequences:**
  - About +1.5–2 GPU-h at the start of P6 (prediction). Capacities may move down slightly: INT4 and the chunked
    configuration are the likeliest.
  - Prompt-level prefix reuse stays impossible, because there are still no repeats, so H4's attribution is
    unchanged.
  - Longer runs cost more GPU time per sweep point at high λ, but only ~1–2 min each.
  - Plan the P6 GPU work for after the Kaggle quota reset (Sat 14 Nov): about 20.6 of 30 h were used in the week of
    9 Nov.

## ADR-014 (2026-11-12): Card-dependent capacity; sustained card test; one-card waterfall; P6 closes without more GPU; LLM before speech in P7 (spec v1.7)
- **Context:** from the dev session's `docs/notes/P6-discussion.md` and the guide's check of the telemetry.
  - **The cards differ.** Every card so far runs at the software power cap (NVML throttle reason 4) under load. At
    ~66–68 W the busy SM clock was 1005 MHz (P5 `GPU-6326f303`, 74 °C), 690 MHz (p6b `GPU-ad3468ad`, 78 °C) and
    540 MHz (p6a `GPU-f7cdccaf`, 78 °C).
  - **Capacity follows the clock.** The best LLM-S configuration's capacity was 180 / 114 / 90 users. That is
    0.179 / 0.165 / 0.167 users per MHz: an observation over 3 cards, not a model. The P5 value used the shorter
    v1.5 windows.
  - **The roofs don't see it.** The burst matmul roof (41–43 TFLOP/s) is the same on every card.
  - **The baseline is clock-insensitive.** It is memory-bound at batch 1 (P4: half the clock, ~6–7 % slower). So
    cross-card improvement factors drift by ~2×.
  - **Speech:** capacity co-located on one T4 is 1.9 users against 114 for text on the same card. ASR runs 2.2×
    slower when it overlaps LLM decode (time-slicing between processes). Dynamic(8) ASR batching can't help at the
    SLO edge: the encoder is compute-bound.
  - **Budget:** P6 overran its GPU budget (≈ 10.4 of 8 h), because low speech capacity makes fixed-count windows
    long.
  - **The student's input:** finish the LLM work on 2 GPUs before more ASR work, and accept the risk of a second
    Kaggle account for GPU quota.
- **Decision:**
  1. A sustained ≥ 60 s matmul test on every GPU at the start and end of each session (SPEC §8.4). Every absolute
     capacity carries its card and sustained clock (SPEC §7.2).
  2. A one-card waterfall (P7-AC0) gives F5 and the headline ratios. Baseline by replay using P3's calibration
     factors; O1 and vLLM by bracket re-check.
  3. P6 closes with its existing measurements (P6-AC3 labels by measured load, P6-AC5 satisfied as stated). H7 is
     judged on GPU time, with the latency interference reported.
  4. In P7 the LLM work (AC0–AC4) runs before speech placement (AC5). AC5 gains an optional CUDA MPS co-location
     variant.
  5. The P7 budget is 18 GPU-h. A second Kaggle account is the student's decision, at their own risk; it is
     recorded per batch.
- **Consequences:**
  - About 4 GPU-h more in P7 (prediction).
  - Absolute capacities in the report are per card. The headline improvement is a one-card ratio.
  - The users-per-MHz observation is a labelled illustration in the threats-to-validity section.
  - P6's speech capacity stays a co-located, single-card result. The placement fix is measured in P7.
