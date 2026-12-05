# P6 analysis: the speech layer. Two processes take turns on one T4, and the ASR's slowed tail sets the capacity

**Configuration:**
- **Speech pipeline** (ARCH §1, §3.3): client → gateway (`POST /v1/speech-translate`, `gateway/app.py`) → ASR server
  (`POST /v1/audio/transcriptions`, `asr/server.py`) → the same prompt builder → vLLM. Three processes plus the load
  generator, all on one machine.
- **ASR:** `openai/whisper-large-v3-turbo` @ `41f01f3` (SPEC §4.4), FP16, SDPA attention, `language=en`,
  `task=transcribe`, greedy. Batching `none` (batch 1) or `dynamic(max 8, wait 0 ms)`.
- **LLM:** the best LLM-S configuration (SPEC §6.2 v1.6): vLLM 0.7.3, FP16, prefix caching on, chunked prefill 512,
  CUDA graphs, with `gpu_memory_utilization` **0.70** so that Whisper (1.62 GB of weights) fits beside it. That gives
  1 729 KV blocks (vLLM log, `p6b-text-svc/20261112T064854-97e1f31`).
- **Hardware:** Kaggle, one session (`p6b`, 2026-11-12 05:44–13:51 UTC, code `97e1f31`). The notebook had two T4s; all
  three processes used **device 0, card `GPU-ad3468ad`**. Every p6b number below comes from this one card.
- **Re-check (P6-AC0(c)):** session `p6a` (2026-11-11 18:15–20:31 UTC, code `84aad9b`), card `GPU-f7cdccaf`.

**Where the numbers come from:**
- p6b numbers: [`p6_speech.py`](p6_speech.py) → [`P6-speech-evidence.txt`](P6-speech-evidence.txt) ("evidence §N").
- p6a numbers: [`p6_recheck.py`](p6_recheck.py) → [`P6-recheck-evidence.txt`](P6-recheck-evidence.txt).
- Client A/B: [`P6-client-ab-evidence.txt`](P6-client-ab-evidence.txt), [`P6-client-ab2-evidence.txt`](P6-client-ab2-evidence.txt).
- Predictions, as committed before each session: [`docs/notes/P6-speech.md`](../notes/P6-speech.md) §3.1 (before p6a,
  `84aad9b`) and §4 (before p6b, `e654b81`). **(prediction)** marks a prediction. **(arithmetic)** marks a number I
  computed *after* the measurement from measured inputs, to check a mechanism. It is not a prediction.
- Clocks: "MHz" on a capacity is the median over the capacity-point runs of the telemetry's mean SM clock over the
  measured window (`figures.sweep_busy_clock`; the value F3 and F5 print). These sessions predate the SPEC §8.4
  sustained card test (v1.7), so this is the clock they have.

---

## 0. Results in seven lines
1. **Speech capacity on one T4: 1.9 users** (0.1875 req/s, bracket [0.1875, 0.2188], `p6b-speech-sweep-none`, ASR
   batch 1, 600 MHz). On the same card, text mode serves **114 users** (11.38 req/s, `p6b-text-coloc-recheck`, gmu
   0.70, 678 MHz). Speech capacity is **61× lower**.
2. **Why:** ASR and vLLM are separate processes, and without CUDA MPS they **time-slice** the GPU. An ASR call that
   overlaps another request's LLM decode takes **818 ms P50 / 1 114 ms P95**, against **371 / 463 ms** when it runs alone:
   **2.2× slower** (pooled, 8 runs, evidence §5). That slowed tail alone puts P95 TTFT_speech at 1.22 s at 0.125 req/s,
   where the ASR queue's P95 is 1.6 ms. Near the edge the queue adds 0.35–0.5 s (P95), and the 1.5 s SLO fails.
3. **H7, GPU time: confirmed.** LLM decode dominates GPU time: 88.5 % of the per-request GPU time at zero load
   (evidence §10). In the profiles, the LLM's share of the two processes' recorded busy time is 66.1–67.5 %. Each
   recorded busy time is only an upper bound, because time-slicing puts the other process's turns inside a kernel's
   recorded duration. In the windows where both processes were traced, vLLM ran alone 77–84 % of the time against
   ASR alone ≤ 2 % (evidence §9).
   **The 30 s window: confirmed.** All 6 451 ASR calls had encoder input (128 mel, 3 000 frames), and encoder time
   does not depend on audio length (slope −0.01 ms per audio second, n 795, evidence §8). **But GPU time is not what
   sets speech latency: interference is** (line 2).
4. **ASR-side improvement (AC5): dynamic(8) batching does not move the SLO edge.** Its capacity is **unresolved,
   < 0.25 req/s** (`p6b-speech-sweep-dyn8`; a harness gap, fixed afterwards in `8a45e03`). At ρ_ASR ≈ 0.1 a second
   request is rarely waiting, so the mean batch is 1.02. The encoder is compute-bound (147–164 ms per utterance at
   B = 1–8, asrbench), so batching could not shorten a call anyway. Beyond capacity it helps: P95 TTFT_speech
   3.97 → 2.68 s at 1 req/s, and 9.97 s (success 3.5 %) → 5.97 s (success 100 %) at 2 req/s.
5. **Quality (AC2):** WER **5.87 %** on the 265 test utterances; end-to-end chrF++ **41.20** vs **42.88** for text
   (−1.68). Output-length guard: n_out +1.06 % vs the P3 reference, cap-hit 0.38 % (1 of 265): both within SPEC 5.4.
6. **P5 re-check under the 60 s rule (AC0(c)):** every capacity came out at about half of P5's. FP16 **28**, + prefix
   **56**, + INT4 **35**, + chunked prefill **90** users (card `GPU-f7cdccaf`, 482–563 MHz), against 50 / 100 / 70 / 180
   (v1.5 protocol, `GPU-6326f303`, 861–1 002 MHz). The card's power-capped clock explains it. The same-card ratios
   hold (prefix 2.00× both, INT4/FP16 0.62 vs 0.70). So no H3–H5 verdict changes.
7. **Next bottleneck: sharing one GPU between two processes.** The fix is placement (ASR on its own GPU, P7-AC5), or
   spatial sharing with CUDA MPS (the P7-AC5 COULD variant).

---

## 1. P6-AC0: the v1.6 items, done first

**(a) Text load pool.** `results/workload/fleurs_en_load.stats.json`: 1 974 unique `en_us` sentences (test 350,
dev 148, train 1 476; few-shot IDs excluded). Representativeness check **PASS**: mean prompt tokens 234.32 vs 234.86
for `test` (−0.23 %, limit ±10 %); P50 233 vs 233; P95 250 vs 252. Long traces come from the pool without repeats
(unit-tested, `tests/test_load_pool.py`). Every run summary from P6 on has the `drift` block. Details:
[`docs/notes/P6-speech.md`](../notes/P6-speech.md) §1.

**(b) Client A/B (M1, fake backend).** TPOT agrees within the tolerance. TTFT does not: aiohttp is lower by 1.72 ms
(P50) / 5.57 ms (P95) at 8 req/s, and by 2.94 / 2.90 ms at 2 req/s. The mechanism is a fixed per-request cost in
httpx, plus burst parsing in the tail at the higher chunk rate. **No P2–P5 verdict or capacity changes:** none of the
249 P2–P5 run summaries has a P95 TTFT within the largest gap (6.28 ms) of an SLO bound. The closest is 17.4 ms away
(`p5b-fp16pc-chk-sweep-strict/20261111T071848-ea2dccd`). Evidence files above; explanation in the notes §2.1.

**(c) P5 capacities re-checked under the 60 s window rule** (`p6a-*-recheck`, one session, one card; strict = relaxed
at every point; `P6-recheck-evidence.txt` §1–§3):

| configuration | P5 [card, MHz] (v1.5 protocol, ≈ 12–45 s windows) | p6a [`GPU-f7cdccaf`, MHz] | ratio |
|---|---|---|---|
| FP16, prefix off | 50 users [`GPU-6326f303`, 861] | **28** [2.812, 3.125] req/s [496] | 0.56 |
| FP16 + prefix | 100 [1 002] | **56** [5.625, 6.25] [482] | 0.56 |
| INT4 + prefix | 70 [895] | **35** [3.5, 3.938] [563] | 0.50 |
| FP16 + prefix + chunked 512 (best) | 180 [925] | **90** [9.0, 10.12] [535] | 0.50 |

- **Prediction (notes §3.1):** FP16 and FP16 + prefix hold; INT4 and chunked drop ~10 %. **Wrong for all four.** Every
  re-check failed at P5's lower point, and the search went down to about half (SPEC §7.3 continued until bracketed).
- **Explanation: the card.** Both cards ran at the software power cap (~65–68 W, 73–78 °C). p6a's busy clock was
  0.48–0.63× P5 session 2's, and the capacities fell 0.50–0.56×. The bandwidth roofs are the same (copy 234–238 GB/s),
  and so is the short matmul (41–43 TFLOP/s). The roofs cannot see a power-capped clock, because they finish before
  the cap engages. That is why SPEC v1.7 adds a sustained card test.
- **The 60 s windows are near steady state:** the drift halves of the capacity-point runs agree within 1.5 ms of P95
  TPOT (FP16 + prefix and chunked, evidence §4). The window's own share of the drop cannot be separated from the
  card's, because both changed at once.
- **Same-card ratios survive:** prefix 2.00× (P5 2.00×), chunked 1.60× (1.80×), INT4/FP16 0.62 (0.70). So H4 stays
  confirmed and H5's capacity part stays refuted for LLM-S.
- **Card dependence (illustration, ADR-014, not a model)**, best configuration (evidence §12):

  | session (card) | users | MHz | users per MHz |
  |---|---|---|---|
  | P5 session 2, v1.5 protocol (`GPU-6326f303`) | 180 | 925 | 0.195 |
  | p6a (`GPU-f7cdccaf`) | 90 | 535 | 0.168 |
  | p6b, gmu 0.70 (`GPU-ad3468ad`) | 114 | 678 | 0.168 |

  ADR-014 quotes 1 005 / 690 / 540 MHz for the same three cards, from a different clock definition. With the one
  definition used here (stated above), the two 60 s-window sessions agree at 0.168 users/MHz. P5's 0.195 also
  carries the shorter windows.
- **For the report:** F3 and F5 now show the p6a values with the card and clock on every row. P5's values sit
  alongside, labelled "v1.5 protocol (≈ 12–45 s windows)" (F3 rows; `report/figures/F5_waterfall_p5_v15.png`). The
  headline one-card F5 is P7-AC0.

---

## 2. Predictions (written before p6b, notes §4; as committed)

**The encoder: fixed work, compute-bound.**
- Whisper pads every utterance to 30 s: 3 000 mel frames, 1 500 positions after the stride-2 convolution.
- 32 layers × 12 d² weights (d = 1 280) ≈ 629 M parameters, so the GEMM work is 2 × 629 M × 1 500 ≈ 1.89 TFLOP.
  Attention adds 4 × 1 500² × 1 280 × 32 ≈ 0.37 TFLOP. Total ≈ 2.3 TFLOP per utterance, whatever its length.
- Every weight byte is used 1 500 times. That is far above the T4's ridge point (≈ 42 TFLOP/s ÷ 235 GB/s ≈ 180
  FLOP/byte), so the encoder is **compute-bound**.
- **(prediction)** 90–150 ms per utterance; flat in batch size and in audio length (±10 %). About 68 % of the encoder's
  FLOPs process padding, since the mean test audio is 9.73 s.

**The decoder: 4 layers, launch-bound.**
- It reads ≈ 0.34 GB of weights per token: a 1.5 ms roofline.
- But eager HF steps launch 100+ small kernels each. **(prediction)** 6–10 ms per token, so 0.17–0.29 s per utterance
  at batch 1, falling ~B-fold per utterance with batching.

**Co-location and capacity.**
- **(prediction)** Time-slicing slows ASR by 1.2–1.6×.
- **(prediction)** At batch 1 the capacity is ASR-queue-bound at 1–2 req/s (10–20 users); dynamic(8) gives 2–3.5
  req/s; low load (0.5 req/s) passes the SLO.

**Scorecard** (notes §4.4; measured values from the evidence file):

| what | predicted | measured | verdict |
|---|---|---|---|
| encoder, B = 1 (alone) | 90–150 ms | 147.4 ms (short group, asrbench, §7) | ✓ (top of range) |
| encoder per utterance vs B (1 → 8) | flat ±10 % | 147 → 164 ms (+11 %), 185.8 at B = 16 | ✓ to B = 8 |
| encoder vs audio length | flat ±10 % | slope −0.01 ms/s over 795 interleaved calls (§8) | ✓ |
| ASR decoder, B = 1 | 0.17–0.29 s | 70 ms (short, 12 tokens), 173 ms (long, 32 tokens) (§7) | short below range: fewer tokens than assumed |
| decoder per utterance at B = 8 | ~B-fold lower | 17.8 ms (short), 49.2 ms (long) | ✓ |
| co-location ASR slowdown | 1.2–1.6× | **2.2×** P50, 2.4× P95 (§5) | ✗ (too small) |
| WER | 4–7 % | 5.87 % (§2) | ✓ |
| chrF++ speech − text | −0.5 to −2.5 | −1.68 (§2) | ✓ |
| KV blocks at gmu 0.70 | 1 700 ± 300 | 1 729 (§11) | ✓ |
| low load 0.5 req/s | SLO pass | P95 TTFT_speech 2.38–2.40 s: **fail** (§3) | ✗ |
| capacity, batch 1 | 1–2 req/s, ASR-queue-bound | **0.1875 req/s**, interference-bound (§4) | ✗ (6–10× too high) |
| capacity, dynamic(8) | 2–3.5 req/s | **< 0.25 req/s**, unresolved (§4) | ✗ |
| H7 profile: LLM share of GPU busy time | 55–75 % | vLLM / (vLLM + ASR) recorded busy time **66.1–67.5 %** (§9) | ✓ (each recorded busy time is an upper bound; the exclusive split in §4.4 favours the LLM more) |
| batch cost | 3.6 GPU-h | 8 h 8 min (student) | ✗ |

---

## 3. Measurements

### 3.1 Quality (P6-AC2; evidence §2)
- WER **5.87 %** (`wer_measured`, Whisper English normaliser, 265 measured utterances). It is identical in all three
  `p6b-speech-svc` runs, and the transcripts are identical too (265/265): greedy decoding is deterministic here.
- End-to-end chrF++ **41.20**, BLEU 15.06, against text mode on the same card **42.88**, BLEU 18.23 (`p6b-text-svc`).
  ASR errors cost 1.68 chrF++ points. Text mode is unchanged from P5 (42.89 in `p5b-fp16pc-svc`).
- SPEC 5.4 guard against the P3 reference (n_out 69.01, cap-hit 0): speech n_out 69.74 (+1.06 %), cap-hit 0.0038
  (1 request of 265); text n_out 68.92 (−0.13 %), cap-hit 0. Both are within the thresholds (10 %, 2 pp), so nothing
  to explain.

### 3.2 Per-stage latency at the measured load levels (P6-AC3, F8; evidence §3)
The load levels are named by their rate relative to the measured capacity (0.1875 req/s), as PHASES v1.7 asks. P50 /
P95 in ms, as ranges over the level's runs; F8 (`report/figures/F8_speech_stages.png`) draws the median over them.

| level (runs) | rate | ASR queue | ASR compute | LLM TTFT | TTFT_speech | decode |
|---|---|---|---|---|---|---|
| zero load, back to back (3) | — | 0 / 0 | 362–365 / 448–464 | 45–46 / 48–49 | 415–420 / **504–524** | 2 554–2 576 / 4 856–5 041 |
| below capacity, achieved 0.66× (**1 run**) | 0.125 offered, 0.124 achieved | 0 / 2 | 429 / 1 024 | 48 / 80 | 487 / **1 216** | 2 864 / 5 706 |
| at capacity (3) | 0.1875 | 0 / 334–350 | 471–486 / 1 049–1 062 | 48–49 / 85–112 | 525–548 / **1 388–1 446** | 2 843–2 882 / 5 180–5 859 |
| overload, achieved 2.2× (3) | 0.5 offered, 0.418 achieved | 0 / 1 533–1 560 | 753–765 / 1 002–1 009 | 73–74 / 141–145 | 921–945 / **2 379–2 398** | 2 714–2 759 / 4 694–4 750 |

Upload is 1–2 ms and gateway overhead 2–3 ms (P50) at every level.

- **The "overload" row is the batch planned as "low load"** (`p6b-speech-lowload`, 0.5 req/s). It was planned before
  the capacity was known. It was offered 0.5 req/s and achieved 0.418 req/s over its 50 measured requests (median
  of 3 runs, evidence §3), which is 2.2× capacity, so it is renamed. It has 50 measured requests
  per run: the SPEC 7.1 exception for low-load points named in PHASES, under which it was planned.
- The "below capacity" level has one run: the 0.125 req/s sweep probe (200 measured).
- **The P50 hardly moves; the P95 does.** From zero load to capacity, the P50 TTFT_speech rises by ~110 ms (415 →
  ~535 ms), while the P95 nearly triples (≈ 510 → ≈ 1 400 ms). The latency problem is a **tail** problem. §4 explains
  where the tail comes from.
- ASR (as the gateway measured it) is 88–92 % of the P50 TTFT_speech at every level. The LLM's first token takes 45–74 ms: prefix caching and
  chunked prefill keep it short.

### 3.3 Capacity at the speech SLO (P6-AC4; evidence §4)
`p6b-speech-sweep-none` (ASR batch 1, 60 s window rule: n_measured = 200 ≥ max(200, ⌈60 λ⌉), and at these rates
200 requests span 13–27 min of send times):

| rate (req/s) | runs | P95 TTFT_speech (s) | P95 TPOT (ms) | verdict |
|---|---|---|---|---|
| 0.125 | 1 | 1.216 | 61.5 | PASS |
| **0.1875** | 3 | 1.388 / 1.446 / 1.395 | 60.6 / 76.5 / 81.2 | **PASS** (median 1.395) |
| 0.2188 | 3 | 1.547 / 1.478 / 1.520 | 66.7 / 61.4 / 63.8 | FAIL (median 1.520) |
| 0.25 | 1 | 1.515 | 60.8 | FAIL |
| 0.5, 1, 2 | 1 each | 2.167, 3.973, 9.967 (early stop) | 54–58 | FAIL |

- **Capacity 0.1875 req/s = 1.875 users** [0.1875, 0.2188], card `GPU-ad3468ad`, 600 MHz. TTFT_speech binds; P95
  TPOT stays ≤ 81 ms, since there are few LLM streams.
- **The edge is soft.** At 0.2188 req/s one of three runs passes (1.478 s). The verdict uses the median of the three
  runs (SPEC 7.1).
- **Drift:** the first half of each measured window has a slightly higher P95 TTFT_speech than the second (1.42–1.51
  vs 1.28–1.38 s at 0.1875). That is the opposite of a filling server. With 200 requests the halves are 100 requests,
  so their P95 is the 5th-largest value and noisy.
- **Text anchor, same card, same co-located memory split** (`p6b-text-coloc-recheck`, vLLM alone on the GPU, gmu
  0.70): 11.38 req/s = **113.8 users** [11.38, 12.65], strict = relaxed, TPOT-bound (P95 TPOT 95.9–97.9 ms at
  capacity). The re-check started from p6a's bracket [9.0, 10.12]; its upper point passed, so it searched upward. This
  card is faster than p6a's (678 vs 535 MHz). Speech capacity is compared only with this anchor, never with p6a.

---

## 4. Explanation: why the speech capacity is 61× below text

### 4.1 The mechanism: two processes take turns on one GPU
- vLLM and the ASR server are separate processes. Each has its own CUDA context.
- Without MPS, a GPU does not run kernels from two contexts at the same moment. It **time-slices**: one context gets
  the GPU for a slice, then the other.
- So when an ASR call runs while another request is decoding on vLLM, Whisper's kernels wait for vLLM's slices, and
  vLLM's decode waits for Whisper's.

The evidence splits every measured ASR call by whether another request's LLM work (prefill + decode) overlapped it
(`analysis/speech.py`, unit-tested; evidence §5). Pooled over the 8 runs at 0.125–0.25 req/s of
`p6b-speech-sweep-none`:

| ASR call | n | compute P50 | compute P95 |
|---|---|---|---|
| alone | 784 | 371 ms | 463 ms |
| overlapped | 816 | 818 ms | 1 114 ms |
| ratio | | **2.20×** | **2.41×** |

- The slowdown is **graded by how much of the call overlapped**: coverage 0 → 371 ms P50; (0, 0.5] → 451; (0.5,
  1) → 743; fully covered → 835 ms (§5).
- The same split holds in every set: at every rate, with dynamic(8), and in the overload runs. Overlapped compute P50
  is 789–853 ms wherever the mean ASR batch is ≤ 1.13.
- The **alone** calls are the same speed as at zero load (364 / 458 ms, `p6b-speech-svc`). Nothing else changed.

### 4.2 Why a 2.2× slowdown of *some* calls fails the SLO: tails and queues (arithmetic)
**Step 1: how many calls get overlapped.**
- A call is overlapped if another request's LLM activity (duration D) touches the ASR call (duration a).
- For Poisson arrivals at rate λ, the chance of that is 1 − e^(−λ(D + a)).
- With D ≈ 2.9 s (decode P50 2.84–2.88 s + LLM TTFT ≈ 0.05 s at capacity, §3) and a ≈ 0.6 s:

  | λ (req/s) | 0.125 | 0.1875 | 0.25 | 0.5 | 1 |
  |---|---|---|---|---|---|
  | **(arithmetic)** overlapped share | 0.35 | 0.48 | 0.58 | 0.83 | 0.97 |
  | measured (§5) | 0.38 | 0.51 | 0.58 | 0.85 | 0.98 |

- The long LLM stream, ~2.9 s per request, is what makes overlap likely even at a fraction of a request per second.

**Step 2: the P95 comes from the overlapped calls.**
- A P95 is the value that only 5 % of calls exceed.
- Once more than 5 % of calls are overlapped, the P95 of ASR compute is drawn from the slow population. At 0.125
  req/s (38 % overlapped) it is ≈ 1.0 s (measured 1 024 ms) instead of 463 ms.
- Add the gateway, the LLM's first token (P95 80 ms) and HTTP: the P95 TTFT_speech is already **1.22 s** at 0.125
  req/s, with the ASR queue's P95 at 2 ms. The interference tail alone uses 80 % of the 1.5 s budget.

**Step 3: the queue starts to count at a utilisation of only ~10 %.**
- The ASR server's utilisation is ρ = λ × E[S]. At 0.1875 req/s, E[S] ≈ 0.49 × 0.37 + 0.51 × 0.82 ≈ 0.60 s
  **(arithmetic)**, so ρ ≈ 0.11. That matches the measured time-weighted mean of 0.11 active ASR calls (§10).
- In a single-server FIFO queue, the fraction of arrivals that wait is about ρ. Once that fraction passes 5 %, the
  P95 of the wait is no longer zero. It is then a sizeable part of one (slow) service time.
- Measured ASR-queue P95: 1.6 ms at 0.125 (ρ ≈ 0.07, just above 5 %); 334–350 ms at 0.1875; 468–496 ms at 0.2188.
  The queue adds the last 0.3–0.5 s, and the SLO fails.

**Lesson.** When one stage's service time is a large share of the SLO, the stage's *tail* sets the capacity long
before its queue builds. Here the tail is not intrinsic to Whisper: it is caused by sharing the GPU.

### 4.3 What the LLM does meanwhile
- At the speech capacity the LLM is nearly idle as a server. The time-weighted mean of active LLM streams is
  0.56–0.59 (§10), so decode runs at batch ~1, with P95 TPOT 61–81 ms.
- Batch-1 TPOT on this card is 40.8–41.4 ms P50 (`p6b-speech-svc`, `p6b-text-svc`), at a mean SM clock of only
  403–479 MHz in those back-to-back runs (power cap; §3, §11). P5 session 2's card gave 29.0 ms (`p5b-fp16pc-svc`).
- The LLM feels the time-slicing too: its P95 TPOT rises from 42.0–42.5 ms at zero load to 60.6–81.2 ms at the speech
  capacity, although only ~0.6 streams are active. It doesn't matter at this load, because TPOT stays far from 100 ms.

### 4.4 GPU time per process: the H7 test (evidence §9, §10)
H7 (SPEC §2 v1.7) is judged on GPU *time*. Three views:

1. **Per-request time on the GPU at zero load** (`p6b-speech-svc`, back to back, so one process works at a time).
   ASR call P50 0.362–0.365 s; LLM prefill + decode P50 2.605–2.621 s. **The LLM holds 88.5 % of the time** (all 795
   measured requests). This is wall time on the GPU, including launch gaps.
2. **The profiler traces** (`p6b-speech-profile`, 3 req/s offered, 1.12 achieved, saturated: P95 TTFT_speech ≈ 101 s,
   so not a latency point; GPU util 97 %). The vLLM and ASR servers each wrote their own trace of a ~2 s window, on
   the same clock (equal `baseTimeNanoseconds`). The GPU time is computed from the trace JSON
   (`trace_analysis.two_process_busy`, unit-tested):

   | run | vLLM busy in its window | ASR busy in its window | sum | common window | vLLM only | ASR only | both recorded at once |
   |---|---|---|---|---|---|---|---|
   | `…133729` | 88.0 % | 45.4 % | 133 % | none (windows 5.9 ms apart) | | | |
   | `…134200` | 91.1 % | 46.6 % | 138 % | 134.9 ms | 103.9 ms (77 %) | 2.3 ms (1.7 %) | 13.4 ms |
   | `…134629` | 89.6 % | 47.8 % | 137 % | 38.8 ms | 32.7 ms (84 %) | 0.3 ms (0.8 %) | 2.4 ms |

   - **Reading it.** The two fractions add up to more than 100 %, and in the common windows 85–89 % of ASR's
     recorded kernel time coincides with vLLM's. Two contexts cannot run kernels at the same instant without MPS, so
     a recorded kernel duration includes time in which the other process held the GPU.
   - So each process's busy fraction is an **upper bound** on its own GPU time, and it is the time-slicing from §4.1
     seen from inside the GPU.
   - The measure the p6b prediction named, the LLM's share of the two recorded busy times (vLLM / (vLLM + ASR)), is
     **66.1 / 67.3 / 67.5 %** (§9). Both terms are upper bounds, so this is only a rough share.
   - The exclusive split in the common windows is the cleaner measure: **vLLM alone 77–84 %, ASR alone ≤ 2 %**.
   - In vLLM's window the forwards are decode-only, 1–4 rows each (§9). The FP16 weight GEMMs are 92.5 % of vLLM's
     busy time at 2–4 rows (cutlass wmma). At 1 row, the cuBLAS GEMV is 55–57 % and the GEMM 34–36 %.
   - ASR's top kernels are memory-efficient attention (fMHA, 26 % of its busy time) and three turing FP16 GEMMs
     (38–41 % together).
3. **At the speech capacity:** mean active LLM streams 0.56–0.59 vs ASR calls 0.11 (§10). The LLM occupies the GPU
   ~5× longer than the ASR.

**Caveat:** the two profiler windows barely overlap (common 0, 135 and 39 ms). The ASR window opens 30 s after the ASR
server's first call, and vLLM's 30 s after the load starts, two different zero points (harness flaw). P7-AC5 must
start both windows at the same wall-clock instant.

**Why HTA failed:** HTA 0.5.0's `TraceAnalysis` creates an `index_correlation` column as int16, then writes row
indices into it. pandas 3.1.1 refuses that upcast once a trace has more than 32 767 events (these have 10 432–20 712
GPU events plus their CPU events). This is a library incompatibility, not a trace defect. The breakdown above uses our
own trace code instead.

### 4.5 The 30 s window (H7 part 2; evidence §7, §8)
- **Every** ASR call in p6b (6 451 calls, all speech runs) had encoder input (128 mel, 3 000 frames): 30 s of audio,
  whatever the utterance's length.
- **Encoder time does not depend on audio length:** over the 795 measured zero-load calls (lengths interleaved by the
  trace), the least-squares slope is −0.01 ms per audio second. P50 is 186.0 ms for audio ≤ 6 s (n 114) and 186.9 ms
  for audio ≥ 15 s (n 63).
- asrbench's group differences (short vs long: −8 % to +25 %) change sign with B, so they are not a length effect.
  The groups ran one after the other on a power-capped card, and the clock moves with time. The interleaved data above
  settles it.
- **Compute-bound, as predicted.**
  - 2.3 TFLOP **(prediction arithmetic)** in 147.4 ms = 15.6 TFLOP/s. That is 76–80 % of this card's sustained matmul
    roof (19.4 / 20.5 TFLOP/s at n = 4 096 / 8 192, `p6b-roofs`, §11).
  - Batching cannot cut the per-utterance encoder time: 147 → 164 ms per utterance from B = 1 to 8.
- **Waste:** about 68 % of the encoder's FLOPs process padding (mean audio 9.73 s of 30 s).

### 4.6 The ASR-side improvement (P6-AC5; evidence §6)
- **Change:** dynamic batching of ASR requests, at most 8, no wait (`p6b-speech-sweep-dyn8`), on the same card in
  the same session as batch 1.
- **Hypothesis (prediction):** batching amortises the decoder (launch-bound) but not the encoder (compute-bound), for
  2–3.5 req/s.

**Result, same offered rates** (median over the runs at each rate):

| rate | runs none / dyn8 | P95 TTFT_speech none → dyn8 (s) | ASR queue P95 (ms) | mean ASR batch (dyn8) | success none / dyn8 |
|---|---|---|---|---|---|
| 0.25 | 1 / 3 | 1.515 → 1.503 | 668 → 455 | 1.02 | 1.000 / 1.000 |
| 0.5 | 1 / 1 | 2.167 → 1.960 | 1 195 → 761 | 1.13 | 1.000 / 1.000 |
| 1 | 1 / 1 | 3.973 → 2.680 | 3 015 → 1 067 | 1.47 | 1.000 / 1.000 |
| 2 | 1 / 1 | 9.967 → 5.972 | 8 932 → 2 566 | 4.97 | 0.035 / 1.000 |

- **Capacity: unresolved, < 0.25 req/s (< 2.5 users).** 0.25 req/s passed once (1.486 s), then failed both
  confirmations (1.515, 1.503 s). No lower rate had been probed, so the sweep stopped with an open bracket [None,
  0.25]. That is a harness gap: the search did not halve further after a failed confirmation of its lowest passing
  point. It is fixed in `8a45e03` (tests first) and affects no earlier phase (no earlier `sweep.json` has that note).
  The result is reported as measured. PHASES v1.7 (ADR-014) accepts it for AC5, with no further P6 GPU runs.
- **Explanation.** At the SLO edge, ρ_ASR ≈ 0.1. A second request is almost never waiting when the server frees up,
  so the mean batch is 1.02 and nothing is amortised. Batching cannot remove the interference either: an overlapped
  call takes 815 ms P50 with dyn8 vs 820 ms without (§5). Above capacity, batches form (1.47 at 1 req/s, 4.97 at 2
  req/s), throughput rises, and the queue's P95 shrinks 2.8–3.5×.
- **Verdict:** an ASR-side batching improvement helps throughput beyond capacity but not capacity at the SLO, because
  (1) the encoder is compute-bound and (2) the SLO edge is set by cross-process interference, not by queueing.
- The lever that targets the cause is placement: P7-AC5 (ASR and LLM on separate GPUs), or CUDA MPS (spatial sharing).

---

## 5. Hypothesis verdicts

| H | statement (SPEC §2) | verdict | evidence |
|---|---|---|---|
| **H7** GPU time (v1.7) | in speech mode on one GPU, LLM decode dominates GPU time | **confirmed** | 88.5 % of per-request GPU time at zero load; vLLM alone 77–84 % vs ASR alone ≤ 2 % of the common traced windows; LLM share of the recorded busy times 66.1–67.5 % (both upper bounds) (§4.4) |
| **H7** 30 s window | the encoder costs a fixed ~30 s window per utterance | **confirmed** | 6 451/6 451 calls at 3 000 frames; slope −0.01 ms/s; compute-bound at 76–80 % of the sustained roof (§4.5) |
| H7 latency (v1.7, reported separately) | what sets speech latency and capacity on one GPU | **time-slicing**: overlapped ASR calls 2.2× (P50) / 2.4× (P95) slower | §4.1–4.2 |
| H4 | prefix caching | still confirmed (same-card ratio 2.00× under the 60 s rule) | §1 (c) |
| H5 | INT4 | capacity part still refuted for LLM-S (same-card ratio 0.62) | §1 (c) |

---

## 6. The next bottleneck
1. **Cross-process time-slicing on one GPU** sets the speech capacity.
   - The ASR would need its own GPU (P7-AC5), or spatial sharing (CUDA MPS, P7-AC5 COULD).
   - **(prediction, to be committed and refined in P7)** With ASR alone on a GPU, calls stay at ≈ 371 / 463 ms
     (P50 / P95). The SLO then leaves ~1 s for queueing, so the capacity becomes ASR-queue-bound, of order 1–2 req/s
     (10–20 users).
2. **Then: Whisper's fixed 30 s window.** About 68 % of the encoder's work is padding, and the encoder is
   compute-bound, so a shorter window would cut ASR time directly. That would be a model change, out of P6's scope;
   it goes in the report as a lever, not a result.
3. **For text mode: the card's power-capped clock** (§1 (c)). It is a measurement issue more than a serving one.
   P7-AC0 measures every waterfall step on one card, with the SPEC 8.4 sustained test.

## 7. Threats to validity and disclosures
- **One card** for all of p6b (`GPU-ad3468ad`). Absolute speech and text capacities are this card's. The 61× ratio
  is a same-card ratio.
- **Few runs on some levels:** the F8 "below capacity" level and the sweep probes have 1 run each (SPEC 7.1 allows it
  for probes), and the dyn8-vs-none comparisons at 0.5–2 req/s are 1 run each.
- **The overload level** has 50 measured requests per run (planned as the PHASES-named low-load point).
- **The overlap split** is computed on the client's clock, with the ASR interval inferred as [t_asr_event − compute,
  t_asr_event]. The gateway hop after the call (P50 2–3 ms) is small next to the intervals compared.
- **Profiler windows** barely overlap (§4.4 caveat), and the profile ran saturated, so its latency is not a data point.
- **GPU-h:** P6 used ≈ 10.4 of its 8 GPU-h budget: p6a ≈ 2.3 h by log (student to confirm on the quota page), p6b
  8 h 8 min (student). The overrun has one cause: at ~0.2 req/s, a 200-request window takes 15–27 min per run.
