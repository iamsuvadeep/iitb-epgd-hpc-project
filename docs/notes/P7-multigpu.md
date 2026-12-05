# P7 notes: multi-GPU (implementation notes and predictions)

Working notes for P7 (spec v1.7, ADR-014). The analysis note for the student is `docs/analysis/P7-multigpu.md`,
written once the results exist. **Everything in §2 is a prediction**, committed before batch `p7a` ran. Predictions
use only numbers that runs already produced (run IDs given).

## 1. Decisions taken within the architecture (implementation level)

- **Sustained card test** (`llmserve roofs --sustained`, SPEC 8.4, ARCH 5). After the burst roofs, each visible GPU
  in turn (`cuda:0`, then `cuda:1`) runs back-to-back 8192³ FP16 matmuls for ≥ 60 s. The device is synchronised
  before the clock starts and after every 8 matmuls, and the loop ends at the first synchronised reading ≥ 60 s.
  - The medians (SM clock, power, temperature) come from the run's own telemetry process (NVML, 10 Hz). Only samples
    of that GPU inside the synchronised window are used.
  - A throttle reason is listed if it is active in > 50 % of the samples; `throttle_share` gives every reason's share.
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set in `run_batch.sh`, so CUDA ordinals, NVML indices and `gpu_uuids` agree. The
    test raises an error if torch's UUID for a device differs from NVML's.
- **Card clock of a capacity** (`analysis/cards.py`): the run's backend GPU UUID, and the median of that card's
  sustained tests within 12 h of the run (one Kaggle session). Sessions before v1.7 have no test; their figures keep
  the busy clock (telemetry mean over the measured window at the capacity point), labelled as such.
- **Baseline replay with fixed factors** (P7-AC0a): `fixed_calibration` in a replay config.
  - Inputs: this session's service-time table, and P3's step-2a factors (k_S 1.0311, d_F +35.0 ms;
    `results/p3-baseline-replay/replay.json`, carried unchanged by `results/p4-baseline-replay/replay.json`).
  - Label: "trace-replay (calibrated; factors from P3 / P4 validation)". The uncalibrated replay is alongside.
  - P4's per-tier (b)-run factors and its (iv) overall scale are replayed on the new table as a labelled sensitivity.
    They were measured on other cards, so they are indicative only.
  - No structure check: there is no open-loop baseline run in this session.
- **Aligned profiler windows** (P6 handover). The runner drives every GPU process's window over HTTP from one thread
  (`profiling/aligned.py`): `/start_profile` to all at load start + `start_s`, `/stop_profile` to all `duration_s`
  later.
  - The ASR server has a `remote` profile mode with those endpoints. It opens and closes the window on its GPU thread,
    between Whisper calls. vLLM opens between engine steps.
  - `profile_window.json` records the send and acknowledge times, and the common window (`overlap_s`).

## 2. Batch p7a (P7-AC0, one-card waterfall): predictions (committed before the run)

**Session:** T4 x2, every capacity on device 0, sustained test on both GPUs at the start and end. Configurations and
search as in p6a/P4; brackets start from the latest measured ones (p6a for vLLM, P4 for O1).

### 2.1 What earlier runs say (measured)

| Quantity | Value | Source |
|---|---|---|
| Baseline service time, card at 705 MHz busy | E2E mean 2.759–2.780 s, TPOT P50 38.9–39.2 ms | `p3-baseline-svc` (GPU-32471e19) |
| Same, card at 1194–1210 MHz busy | 2.827–2.862 s, 40.0–40.6 ms | `p5b-hf-svc` (GPU-6326f303) |
| Baseline replay capacity | strict 0.0243 req/s (0.24 users); relaxed 0.136 req/s (1.36 users), range 1.25–1.38 | `p3-baseline-replay`, `p4-baseline-replay` |
| O1 dynamic(16) relaxed capacity | 0.6 req/s (6.0 users), bracket [0.6, 0.7], busy clock 924 MHz | `p4-o1-dyn16-sweep` (GPU-a0ffb577) |
| vLLM, p6a card (60 s windows) | FP16 28.1 / +prefix 56.3 / +INT4 35.0 / +chunked 90.0 users at busy 496 / 482 / 563 / 535 MHz | `p6a-*-recheck` (GPU-f7cdccaf) |
| Best configuration, p6b card at gmu 0.70 | 113.8 users at busy 678 MHz | `p6b-text-coloc-recheck` (GPU-ad3468ad) |

Users per busy MHz for the best configuration under 60 s windows: 90.0 / 534.6 = 0.168 and 113.8 / 677.6 = 0.168
(an observation on two cards, not a model). For the other configurations, from p6a only: FP16 0.0567, + prefix 0.117,
+ INT4 0.0621 users per MHz.

### 2.2 Predictions

`f` is the busy SM clock at each configuration's capacity point, measured in the same runs. Kaggle T4s seen so far
span f ≈ 480–1005 MHz.

| Step | Prediction | Reasoning |
|---|---|---|
| Sustained test | sustained clock ≈ 0.7–1.0 × the vLLM busy clock of the same card; sustained TFLOP/s ≈ 18–30; reason `sw_power_cap` in > 50 % of samples on both GPUs | n = 8192 FP16 matmul keeps the tensor cores at full power, so the power cap pulls the clock below a serving load's. P3's ~60 s matmul gave 21.6 / 24.2 TFLOP/s on two cards (ADR-010). |
| Baseline service time | E2E mean 2.75–2.90 s, TPOT P50 38.5–41 ms, whatever the card | Batch-1 decode is weight-read bound: 6.4 GB per token ÷ ~234 GB/s ≈ 27 ms + overheads. The two cards above differ by 1.7× in clock and 2–4 % in service time. |
| Baseline replay | strict 0.22–0.26 users; relaxed 1.25–1.45 users; uncalibrated ≥ calibrated | Same service time ⇒ same queue. P3 and P4 gave 0.243 and 1.36. |
| O1 relaxed | bracket [0.6, 0.7] holds, or the search moves down by one bisection step: 5–6.5 users | Weight GEMMs run at the bandwidth roofline at B ≤ 16 (P4-AC6), so the clock matters little. The 60 s window makes no difference at 0.6 req/s (P4 already measured 202 requests ≈ 340 s). |
| vLLM FP16 | 0.057 × f users (±15 %) | p6a ratio |
| + prefix caching | 2.0× FP16 (1.8–2.2×) | same-card ratio 2.00 in P5 and in p6a |
| + INT4 (with prefix) | 0.55–0.70 × "+ prefix" | same-card 0.70 (P5), 0.62 (p6a); the AWQ GEMM's per-stream slope is larger |
| + chunked prefill (best) | 0.168 × f users (±10 %); 1.5–1.8 × "+ prefix" | users per MHz above; same-card 1.60 (p6a), 1.80 (P5) |
| Strict vs relaxed, vLLM | equal for all four | every vLLM capacity so far is TPOT-bound |
| Headline ratio (strict, best ÷ baseline, one card) | ≈ 0.168 f ÷ 0.24: ≈ 350× at f = 500, ≈ 700× at f = 1000 | from the two rows above; it scales with the card's clock because the baseline does not |
| Relaxed ratio, O1 ÷ baseline | 3.5–5× | P4 gave 4.4× across cards |

If the card is faster than p6a's (f > 540 MHz), the vLLM re-checks pass both bracket points and search upward. That
costs one probe per doubling, plus bisection and confirmation. If it is slower, they search downward, as in p6a.

### 2.3 Cost (prediction)

| Item | GPU time |
|---|---|
| Setup (venvs, LLM-S FP16 + INT4 weights), pytest | ~20 min |
| Sustained tests: 2 GPUs × 2 × (60 s + warm-up) + burst roofs | ~8 min |
| Four vLLM re-checks: 6 bracket runs each + ~2–5 search runs; ~2.5–3 min per run (server start + CUDA graphs + ≥ 66 s of load) | ~2–2.5 h |
| O1 re-check: 6 runs × ~6.5 min (+ 2–4 if it moves) | 40–65 min |
| Baseline service time: 3 × (20 + 265 back to back, ~2.8 s each) ≈ 3 × 13.5 min | ~40 min |
| **Total** | **≈ 4–4.5 GPU-h** |

## 3. Batch p7b (P7-AC1–AC4, LLM-L on 2 GPUs): predictions (committed before the run)

**Session:** T4 x2, one session, so the H6 pair ((a) vs (c)) and the scaling pair ((b) vs (c)) are same-session
comparisons (SPEC 7.2).
- **Setting:** every LLM-L configuration uses the best LLM-S settings: prefix caching, chunked prefill 512,
  max_model_len 2048, max_num_seqs 256, gmu 0.90, CUDA graphs.
- **Balancer:** (b) and (c) both go through our balancer, with 1 and 2 replicas.
- **Prompts:** the Llama 3.1 and 3.2 templates (date pinned) render the same token sequence. Under the LLM-L
  tokenizer the shared prefix is 203 tokens and the mean prompt is 234.86 tokens (offline count with
  `prompts.token_stats` on the `test` manifest, as for LLM-S). So the workload is identical for LLM-S and LLM-L.

### 3.1 Inputs (measured)

| Quantity | Value | Source |
|---|---|---|
| Copy bandwidth roof | 234.1–237.6 GB/s (four runs, two cards) | `p5b-roofs`, `p6a-roofs` |
| LLM-S FP16 batch-1 TPOT P50 | 29.0 ms for 6.02 GiB of weights: 1.03× the weight-read roofline | `p5b-fp16pc-svc` |
| LLM-S INT4 batch-1 TPOT P50 | 17.3 ms for 2.14 GiB: ≈ 1.77× its weight-read roofline (dequantisation) | `p5b-int4pc-svc` |
| TPOT P50 vs concurrent streams (P5 card, 925 MHz busy) | FP16 + chunked 23.4 + 1.01 ms × N; INT4 9.9 + 2.26 ms × N | `docs/analysis/P5-engine-quant.md` §5 (fits over P5 session-2 sweeps) |
| Best LLM-S, users per busy MHz | 0.168 | §2.1 |
| LLM-S INT4 (with prefix), users per busy MHz | 0.0621 | §2.1 |

### 3.2 Predictions

| Item | Prediction | Arithmetic |
|---|---|---|
| Topology (AC1) | the two T4s hang off the CPU's PCIe (topo `PHB`/`NODE`/`SYS`, not `PIX`); P2P **not** available; NCCL transport `SHM` (through host memory) | cloud VMs rarely expose P2P between T4s |
| All-reduce, 8 KiB | 15–40 µs per op (latency-bound) | PCIe + SHM round trips, NCCL LL protocol |
| All-reduce, 64 MiB busbw | 3–8 GB/s | PCIe Gen3 x16 ≈ 12 GB/s per direction; SHM copies twice |
| (a) TP=2 FP16, batch-1 TPOT P50 | 36–44 ms | 16.06 GB ÷ 2 = 8.03 GB per GPU ÷ 235 GB/s = 34.2 ms (× 1.03, as LLM-S) + 64 all-reduces × 25 µs ≈ 1.6 ms + CPU sync |
| (b) INT4, batch-1 TPOT P50 | 28–38 ms | 5.73 GB, of which embedding 1.05 GB (rows gathered, not streamed) and lm_head 1.05 GB FP16: 3.63 GB AWQ ÷ 235 GB/s × 1.77 = 27.3 ms + 1.05 GB ÷ 235 GB/s ≈ 4.5 ms |
| (a) weights and KV | ≈ 7.5 GiB of weights per GPU; KV 3.5–5 GiB per GPU (55–80 k tokens at 64 KiB per token per GPU) | gmu 0.90 × 15 GiB − weights − ~1.2 GiB (activations, graphs, NCCL buffers) |
| (b) weights and KV | ≈ 5.4 GiB of weights; KV 6–7.5 GiB (≈ 50–60 k tokens at 128 KiB per token) | as above |
| KV-bound? | no: at capacity ≲ 40 streams × ~300 tokens ≈ 12 k tokens | |
| (a) capacity | **0.08–0.15 users per busy MHz of the slower card** (≈ 0.7 × the best LLM-S on the same clock); strict = relaxed | per-stream slope ∝ FLOPs per token per GPU: 8.03/3.21 ÷ 2 = 1.25 × LLM-S's 1.01 ms ≈ 1.26 ms per stream, intercept ~31 ms ⇒ streams at P50 TPOT 80 ms ≈ 39 vs 56 for LLM-S; TP=2 runs at the pace of the slower card |
| (b) capacity (1 GPU) | **0.012–0.03 users per busy MHz** (≈ 0.3 × LLM-S INT4) | AWQ slope 2.26 × 2.5 ≈ 5.7 ms per stream, intercept ~26 ms ⇒ ≈ 10 streams vs ≈ 31 for LLM-S INT4 |
| (c) capacity (2 replicas) | 2 × (b) × η, **η = 0.85–1.0** (scaling efficiency, AC4) | the balancer is free (M1 check); η < 1 only from the second card's lower clock: η ≈ (1 + f₁/f₀)/2 |
| **H6** | **refuted:** (a) ≈ 2–5 × (c) | INT4 on sm75 has no Marlin kernel. The AWQ GEMM's cost per extra stream is ~2.2× FP16's (P5), so INT4 trades memory, which is not the limit here, for compute, which is. TP's all-reduce costs ~2 ms of a ~40–80 ms step. |
| Comm share in (a) (AC3) | decode steps: 4–12 % of the forward span in all-reduce kernels at 1 req/s; similar or lower at 4 req/s; ~64 all-reduce kernels per forward | 64 × 25 µs ≈ 1.6 ms of ~38 ms; the NCCL kernel time also includes waiting for the other rank, so it reads high |
| Quality | LLM-L FP16 chrF++ 43–48 (above LLM-S's 42.9); INT4 within −2 of LLM-L FP16; cap-hit ≤ 1 %; n_out within 10 % of the P3 reference | a larger model of the same family |
| LLM-S best, 2 vs 1 replicas (optional) | 2rep ÷ (2 × 1rep) = 0.85–1.0; the 2-replica search may hit max_rps 29 on a fast card | as (c) |

### 3.3 Cost (prediction)

| Item | GPU time |
|---|---|
| Setup + weights (8B FP16 16 GB, INT4 5.7 GB, LLM-S) | ~30 min |
| Sustained tests ×2, all-reduce bench | ~15 min |
| (a), (b), (c) sweeps: ~9–12 runs each, ~4–6 min per run (8B load + graph capture ~2–3 min + ≥ 66 s of load; 200 s windows at low λ) | ~2.5–3 h |
| (a) svc 3 × ~10 min, (b) svc 3 × ~13 min | ~70 min |
| (a) profiles 2 × 3 × ~4 min | ~25 min |
| Optional LLM-S 1 vs 2 replicas | ~1–1.3 h |
| **Total** | **≈ 5–6.5 GPU-h** |

## 4. Batch p7c (P7-AC5, speech placement): predictions (committed before the run)

**Session:** T4 x2.
- **Placements:** split (ASR on GPU 1, LLM on GPU 0) vs co-located (both on GPU 0), re-measured in the same session.
  The co-located re-check starts from P6's bracket.
- **Setting:** the LLM is the best LLM-S configuration at gmu 0.70 in both placements, so only the placement changes.
- **Profiles:** both placements, with the profiler windows aligned.
- **MPS:** the probe, then a co-located sweep under MPS only if the probe works.

| Item | Prediction | Reasoning |
|---|---|---|
| Split, ASR call time | P50 ≈ 0.37 s, P95 ≈ 0.46 s at every load (no slowdown from overlap) | ASR alone 371 / 463 ms (`p6b-speech-sweep-none`, non-overlapped calls) |
| Split capacity | **1.2–2.0 req/s (12–20 users)**, ASR-queue bound | M/D/1 with S ≈ 0.37 s. At ρ = 0.6 (1.6 req/s) the mean wait is 0.28 s and the P95 TTFT_speech ≈ 0.85 + 0.46 + 0.05 ≈ 1.35 s ≤ 1.5 s. At ρ = 0.7 it is ≈ 1.7 s (fails). |
| Co-located re-check | 1.5–2.5 users (± one search step around P6's [0.1875, 0.2188] req/s) | same mechanism as P6; the overlapped ASR call time scales with the card's clock |
| Split ÷ co-located | **6–10×** | from the two rows above |
| MPS probe | 60 % "not usable" (binary or permission missing in the container) | Kaggle runs unprivileged containers |
| MPS co-located (if usable) | ASR overlapped slowdown 1.3–1.6× instead of 2.2×; capacity 1.4–2× time-sliced, well below split | spatial sharing removes context-switch serialisation, but both processes still share SMs and bandwidth |
| Aligned profiles | `overlap_s` ≥ 4.5 s of the 5 s window in every run (P6: 0–0.135 s) | runner-aligned start |
| Cost | ~3.5 GPU-h without the MPS sweep, ~5–5.5 h with it | split sweep ~50 min; co-located re-check 6 × ~19 min ≈ 2 h (200 requests at ~0.2 req/s); profiles ~30 min; setup with audio ~25 min |

**P7 total (prediction):** p7a 4–4.5 + p7b 5–6.5 + p7c 3.5–5.5 ≈ 12.5–16.5 of 18 GPU-h.

## 5. M1 harness check: the balancer hop (measured, dev-only; never a GPU result)

- **Setup:** `p7-lb-direct` vs `p7-lb-1rep`, with the stepped fake server, the 8 req/s trace (480 measured requests)
  and the aiohttp client with 2 workers, 3 clean runs each (`docs/analysis/P7-lb-hop-evidence.txt`). Clean direct
  runs: `20261112T193229-eafa205`, `20261112T195135/195249/195403-bb8b1d6`. Clean balancer runs:
  `20261112T195517/195632/195747-bb8b1d6`. Every run is send-lag valid.
- **Result:** the balancer adds **+2.27 ms to P50 TTFT and +3.82 ms to P95 TTFT**, and nothing measurable to TPOT
  (+0.10 / +0.03 ms).
- **Reading it:** that is 0.2–0.4 % of the 1 s strict TTFT bound. O4(b) and O4(c) both pass through the balancer, so
  the scaling efficiency (AC4) is unaffected. O4(a) is direct; its comparison with (c) carries a ≈ 2–4 ms TTFT handicap
  for (c), which is negligible against the SLO.
- **Disclosure:** the first set (`…-eafa205`, 5 of 6 runs `git_dirty`, because P7 code was edited while they ran) agrees
  within 0.5 ms and is kept.

## 6. p7b: two lines produced no data; batch p7d re-runs them

| p7b line | What happened (measured) | Fix | GPU time lost (by log) |
|---|---|---|---|
| `allreduce --exp-id p7b-allreduce` | NCCL initialised (2.21.5), then both ranks died on "No backend type associated with device type cpu": the per-rank timings were all-reduced in a CPU tensor over the NCCL group (the gloo test on the Mac accepts CPU tensors). The parent then waited for the queue's 1800 s timeout. The run dir kept `topo.txt` and the NCCL logs. | `da867e1`: timings reduced on the benchmark device; the parent fails within seconds when a rank dies. Tests first, both reproduced. | ≈ 0.5 h |
| `p7b-l-fp16tp2-profile-r1`, `-r4` (6 runs) | `/start_profile` was acknowledged at load start + 15 s, and the engine never stepped again (no metrics line after it; `PythonTracer::stop() was not called` at shutdown). Every request timed out after 900 s: 9 of 225 succeeded in r1 rep 0 (the ones before the window), and no trace was written. vLLM 0.7.3 TP=2 deadlocks when its profiler toggles while both ranks are mid-step. P5/P6 one-GPU profiles never did this. | `profile.bracket_load`: the window opens before the first request and closes after the last response (engine idle at both edges), on a short trace (30 requests at 1 req/s, 60 at 4 req/s). Tested on the stub vLLM. | ≈ 1.9 h |

- **The failed runs:** kept as committed (`results/p7b-l-fp16tp2-profile-r*/`, `results/p7b-allreduce/`) and never used as
  latency points.
- **Topology** (AC1, from `results/p7b-allreduce/20261113T054756-0e7ca57/topo.txt` and its NCCL logs):
  - `nvidia-smi topo -m` gives **PHB** between the GPUs (through the CPU's PCIe host bridge).
  - `topo -p2p r` reports **OK** both ways, and torch `can_device_access_peer` is True.
  - NCCL still chose **`SHM/direct/direct`** (through host memory) on both channels. By default NCCL uses P2P only
    up to PXB, not across a host bridge.
  - My prediction "P2P not available" was half wrong: P2P is available, but NCCL does not use it here. The transport
    I predicted (SHM) is right.
- **p7d** (`platforms/kaggle/batches/p7d.txt`, ≈ 1 GPU-h predicted): sustained tests ×2, all-reduce, 2 × 3 bracketed
  profiles. Its predictions are §3.2's rows for the all-reduce (8 KiB 15–40 µs; 64 MiB busbw 3–8 GB/s) and the comm
  share (4–12 % of a decode forward), unchanged.

## 7. First look at p7a and p7b (measured; the analysis note will explain)

**Sustained card test** (`p7a-roofs`, `p7b-roofs`; each card at session start / end):

| Card | Sustained | Where |
|---|---|---|
| `GPU-3de20c73` (p7a device 0) | 585 / 525 MHz, 30.3 / 28.4 TFLOP/s, 70 / 77 °C | the waterfall's card |
| `GPU-d1f50dd3` (p7a device 1) | 600 / 615 MHz | |
| `GPU-9ece4097` (p7b device 0) | 600 / 540 MHz | |
| `GPU-f00129c2` (p7b device 1) | 615 / 600 MHz | |

- All four cards are power-capped (`sw_power_cap` in every sample) at 65.6–68.0 W.
- Burst roofs: copy 232.6–235.6 GB/s, matmul 40.8–43.3 TFLOP/s.

**p7a (AC0, one card `GPU-3de20c73`, sustained median 555 MHz):**
- **Baseline replay** (`p7a-baseline-replay`): strict 0.0238 req/s = **0.238 users** (uncalibrated 0.248); relaxed
  0.1345 req/s = **1.345 users** (uncalibrated 1.360; P4 (iv) sensitivity 1.22). The service-time runs give TPOT P50
  39.2–39.3 ms, E2E mean 2.80 s, chrF++ 42.92, n_out 69.0, cap-hit 0: the P3 reference, reproduced.
- **O1 dynamic(16) relaxed** (`p7a-o1-dyn16-recheck`): **7.0 users**, bracket [0.7, 0.7875]. The upper P4 point
  passed, so the search moved up. Busy clock 1021 MHz.
- **vLLM, strict = relaxed** (`p7a-*-recheck`; users, busy clock at capacity):

  | Configuration | Users | Busy clock | Bracket (req/s) |
  |---|---|---|---|
  | FP16 | **35.2** | 567 MHz | [3.516, 3.906] |
  | + prefix caching | **78.1** | 636 MHz | [7.812, 9.375] |
  | + INT4 | **44.3** | 658 MHz | [4.431, 4.923] |
  | + chunked prefill (best) | **113.8** | 659 MHz | [11.38, 12.65] |

  All four moved up from their p6a brackets.
- **Headline strict ratio, one card:** 113.8 / 0.238 = **478×**.

**p7b (AC2/AC4, cards `GPU-9ece4097` + `GPU-f00129c2`):**

| Config | Capacity (strict = relaxed) | Busy clock at capacity | Batch-1 TPOT P50 | Memory (vLLM log) | chrF++ / n_out / cap-hit |
|---|---|---|---|---|---|
| (a) TP=2 FP16 (`p7b-l-fp16tp2-sweep`, `-svc`) | **90 users** [9.0, 10.0] req/s | GPU 0 960, GPU 1 857 MHz | 51.2–51.5 ms | 7.51 GiB of weights + 5.43 GiB KV per GPU, 4 400 blocks | 47.52 / 66.3 / 0 |
| (b) INT4, 1 replica (`p7b-l-int4-1rep-*`) | **16 users** [1.6, 1.8] | 599 MHz | 46.7–47.1 ms | 5.37 GiB of weights, 3 333 blocks | 45.97 / 66.3 / 0 |
| (c) INT4, 2 replicas (`p7b-l-int4-2rep-sweep`) | **32 users** [3.2, 3.6] | 592 / 586 MHz | (= b) | (= b, per GPU) | (= b) |
| LLM-S best, 1 replica (`p7b-s-best-1rep-sweep`) | **112.5 users** [11.25, 12.5] | 674 MHz | | | |
| LLM-S best, 2 replicas (`p7b-s-best-2rep-sweep`) | **≥ 200 users**, unresolved | | | | |

- The LLM-S two-replica sweep passed 10 and 20 req/s (1 run each). At 29 req/s, 3 attempts were send-lag invalid
  (P99 12.9–15.4 ms: the client's limit). Every one of them failed the SLO as well, so the upper bracket is
  unmeasured. Its efficiency is ≥ 200 / 225 = 0.89, a lower bound from probes only.

**Scorecard against §2.2 and §3.2:**

| Prediction | Measured | Verdict |
|---|---|---|
| Sustained clock 0.7–1.0 × busy clock; 18–30 TFLOP/s; power cap | 525–615 MHz vs vLLM busy 567–659 MHz (0.80–0.98); 28.4–31.8 TFLOP/s; power cap on every card | clock ✓; TFLOP/s ✗ (slightly above 30); cap ✓ |
| Baseline E2E mean 2.75–2.90 s, TPOT 38.5–41 ms | 2.80 s, 39.2–39.3 ms | ✓ |
| Baseline replay strict 0.22–0.26, relaxed 1.25–1.45 users | 0.238, 1.345 | ✓ ✓ |
| O1: bracket holds or moves down; 5–6.5 users | moved **up**: 7.0 users | ✗ |
| FP16 0.057 × f (±15 %) | 0.0621 × 567 | ✓ |
| + prefix 1.8–2.2 × FP16 | 2.22× | ✗ (just above) |
| + INT4 0.55–0.70 × "+ prefix" | 0.567 | ✓ |
| Best 0.168 × f (±10 %); 1.5–1.8 × "+ prefix" | 0.1728 × 659; 1.46× | ✓; ✗ (just below) |
| Strict = relaxed (vLLM) | equal for all four, and for every p7b configuration | ✓ |
| Headline ≈ 0.168 f / 0.24 | 478× vs 461× at f = 659 | ✓ |
| O1 ÷ baseline relaxed 3.5–5× | 5.2× | ✗ (just above) |
| (a) batch-1 TPOT 36–44 ms | 51.2–51.5 ms | ✗ (16–28 % slower) |
| (b) batch-1 TPOT 28–38 ms | 46.7–47.1 ms | ✗ |
| (a) KV 3.5–5 GiB per GPU | 5.43 GiB | ✗ (more than predicted) |
| (b) KV 50–60 k tokens | 3 333 × 16 = 53.3 k | ✓ |
| (a) 0.08–0.15 users per busy MHz of the slower card | 90 / 857 = 0.105 | ✓ |
| (b) 0.012–0.03 users per busy MHz | 16 / 599 = 0.0267 | ✓ |
| Scaling efficiency (c) 0.85–1.0 | 32 / (2 × 16) = 1.00 | ✓ (at the edge) |
| **H6 refuted**, (a) ≈ 2–5 × (c) | 90 / 32 = **2.8×** | ✓ (H6 refuted) |
| LLM-L FP16 chrF++ 43–48; INT4 within −2 | 47.52; −1.55 (45.97) | ✓ ✓ |

**Surprises to explain in the analysis note:**
- Under TP=2 the GPUs run at 857–960 MHz busy, far above the ~600 MHz of a single-GPU configuration on the same
  cards. Each GPU computes half of every layer and waits for the all-reduce, so it draws less power and the power cap
  lets the clock rise.
- Both 8B batch-1 TPOTs are slower than the weight-read arithmetic.
- O1 moved up (busy 1021 MHz: also a low-power load).
- The same LLM-S best configuration measured 113.8 and 112.5 users on two different cards, at busy 659 and 674 MHz:
  it reproduces.

## 8. First look at p7c (AC5, measured) and the p7d split re-check (prediction, committed before the run)

**Session p7c:** cards `GPU-d0d66ad8` (device 0: LLM; ASR too when co-located) and `GPU-bb372a80` (device 1: ASR when
split).
- Sustained test, start / end: 600 / 600 MHz and 600 / 615 MHz, 31.1–31.6 TFLOP/s, power cap on both (`p7c-roofs`).
- About 8.0 GPU-h by log: the two co-located searches at ~0.2–0.6 req/s took 3.6 h and 3.0 h.
- Kaggle account not recorded.

| Placement (one session) | Capacity at the speech SLO | Bracket (req/s) | Gateway ASR round trip at the capacity point, P50 / P95 |
|---|---|---|---|
| Split: ASR GPU 1, LLM GPU 0 (`p7c-speech-split-sweep`) | **10 users** by protocol (see below) | [1.0, 2.0] | 394–397 / 845–892 ms at 1.0 req/s |
| Co-located on GPU 0, time-sliced (`p7c-speech-coloc-recheck`) | **2.7 users** (P6: 1.9 on `GPU-ad3468ad`) | [0.2735, 0.3282] | 457–478 / 1 345–1 415 ms |
| Co-located on GPU 0 under **CUDA MPS** (`p7c-speech-coloc-mps-recheck`) | **5.5 users** | [0.547, 0.6564] | 590–598 / 1 345–1 371 ms |

- **At equal load** (0.2188 req/s), the ASR round trip is P95 1 081–1 119 ms time-sliced vs 872–887 ms under MPS.
  P95 TTFT_speech is 1.173–1.217 s vs 0.942–0.976 s. MPS removes much of the time-slicing penalty.
- **Why the split bracket is wide.** 2.0 req/s passed its single probe (P95 TTFT_speech 1.493 s ≤ 1.5 s). The three
  bisection steps SPEC 7.3 allows then went above it (2.98, 2.49, 2.245 req/s, all failing). The two confirmation runs
  at 2.0 failed (1.539, 1.575 s), so the bracket fell back to the last confirmed passing point, 1.0.
  - That is protocol-compliant ("≤ 3 bisection steps") but coarse.
  - At 2.0 req/s the split placement misses the SLO by ≈ 39 ms (median P95). The ASR round trip there is P95
    1.42–1.50 s, ASR queueing at ρ ≈ 0.8.
- **MPS probe** (`results/kaggle-logs/mps-probe-*.txt`): `nvidia-cuda-mps-control` is in `/opt/bin`, the container runs
  as root in Default compute mode, the daemon started, and 2 client processes shared one MPS server. **Usable.**
- **Aligned profiler windows:** `overlap_s` 4.596–4.622 s (split) and 4.447–4.525 s (co-located) of the 5 s windows;
  P6 had 0–0.135 s. Both processes' traces are in each run (`p7c-speech-*-profile`; traces in the student's
  `p7c-traces.zip`, gitignored).

**Scorecard against §4:**

| Prediction | Measured | Verdict |
|---|---|---|
| Split ASR call P50 ≈ 0.37 s, P95 ≈ 0.46 s at every load | round trip incl. queue: P50 0.39–0.40 s, P95 0.85–0.89 s at 1.0 req/s; P95 1.42–1.50 s at 2.0 | ✗ (queueing larger than predicted) |
| Split capacity 1.2–2.0 req/s (12–20 users) | 1.0 by protocol, bracket [1.0, 2.0]; 2.0 fails by 39 ms | unresolved, so the p7d re-check |
| Co-located 1.5–2.5 users | 2.7 | ✗ (just above) |
| Split ÷ co-located 6–10× | ≥ 3.7× by protocol | unresolved (p7d) |
| MPS probe "not usable" (60 %) | usable | ✗ |
| MPS capacity 1.4–2 × time-sliced, well below split | 2.0×; 5.5 < 10 | ✓ ✓ |
| `overlap_s` ≥ 4.5 s | 4.447–4.622 s (two co-located runs just below 4.5) | ✓ (≈) |

**p7d split re-check, prediction:**
- The 1.0 req/s anchor passes (P95 TTFT_speech 0.9–1.0 s, as p7c).
- The capacity lands in **[1.5, 2.0) req/s, most likely 1.75–1.875 (17.5–18.8 users)**. At 2.0 the split placement
  missed by only 2.6 % in p7c. The ASR queue grows steeply near ρ ≈ 0.8 (M/G/1: the wait scales like ρ/(1 − ρ)), so a
  ~10 % lower rate brings P95 down by more than the 39 ms needed.
- **Card caveat:** p7d runs on another card. The ASR encoder is compute-bound (asrbench, P6), so a card with a
  sustained clock ≥ 10 % below p7c's 600 MHz could shift the bracket down one step. The analysis gives both sessions'
  sustained clocks and the anchor's agreement.
- **Cost:** ≈ 45 min (≈ 10 runs × ~4 min: vLLM + Whisper start ≈ 2.5 min plus ≥ 66 s of load).

## 9. First look at p7d (measured) and batch p7e (prediction, committed before the run)

**Session p7d** (2026-11-14 17:29–18:41 UTC, code `697a6b7`): cards `GPU-2545544d` (device 0: LLM) and
`GPU-0ed66512` (device 1: ASR in the split runs). About 1.2 GPU-h by log. Kaggle account not recorded.
- **Sustained test, start / end** (`p7d-roofs/20261114T174014-697a6b7`, `…T183910-697a6b7`):
  - `GPU-2545544d`: 570 / 510 MHz, 29.50 / 27.66 TFLOP/s, 71 / 78 °C;
  - `GPU-0ed66512`: 600 / 585 MHz, 30.96 / 30.24 TFLOP/s, 62 / 67 °C;
  - `sw_power_cap` on both. Burst copy 234.4 / 237.2 GB/s, matmul 43.90 / 41.32 TFLOP/s.
- **Kaggle pytest:** 1 failed, 580 passed. The failure was my test, not the code:
  `test_a_crashed_rank_fails_fast…` assumed that NCCL cannot start, which is true on the Mac and false on two T4s.
  It now uses an unknown c10d backend, which makes both ranks die on every platform.

### 9.1 All-reduce microbenchmark (AC1, `p7d-allreduce/20261114T174226-697a6b7`)

NCCL 2.21.5, 2 ranks, transport `SHM/direct/direct` on 2 channels (through host memory), although torch reports P2P
access both ways (as in p7b's topology, §6). All 14 sizes were checked for correctness.

| Size | Time per all-reduce (median) | Bus bandwidth (median) |
|---|---|---|
| 8 KiB | 88.9 µs | 0.09 GB/s |
| 64 KiB | 90.4 µs | 0.73 GB/s |
| 128 KiB | 96.3 µs | 1.36 GB/s |
| 1 MiB | 315.8 µs | 3.32 GB/s |
| 8 MiB | 2.10 ms | 3.99 GB/s |
| 64 MiB | 16.79 ms | 4.00 GB/s |

- **Two regimes:** below ~128 KiB the time is flat at 85–96 µs (latency-bound: a fixed cost per operation). From
  ~8 MiB on, the bus bandwidth plateaus at ≈ 4.0 GB/s (bandwidth-bound).
- **Scorecard (§3.2):** 8 KiB in 15–40 µs ✗ (88.9 µs, 2.2–5.9× slower); 64 MiB busbw 3–8 GB/s ✓ (4.00).

### 9.2 Split speech placement re-check (AC5, `p7d-speech-split-recheck`)

| Rate (req/s) | Runs: P95 TTFT_speech (s) | Verdict | ASR queue P95 (ms) | ASR compute P50 / P95 (ms) |
|---|---|---|---|---|
| 1.0 (p7c anchor) | 0.934, 0.871, 0.858 | pass 3/3 | 402–467 | 327–337 / 416–433 |
| 2.0 | 1.480, 1.439, 1.542 | pass 2/3, median 1.480 ✓ | 982–1 053 | 338–342 / 447–452 |
| 2.245 | 1.646, 1.678, 1.709 | fail 3/3 | 1 203–1 247 | 335–336 / 434–438 |
| 2.49, 2.98, 3.96 (1 run each) | 2.017, 5.105, 7.380 (early stop) | fail | | |

- **Capacity: 2.0 req/s = 20 users, bracket [2.0, 2.245]** (3 bisection steps, SPEC 7.3). The re-check passed
  p7c's upper point, so it searched upward.
- **The 2.0 point is the edge.** Across both sessions it passed 3 of 6 runs: p7c 1.493 (probe), 1.539, 1.575; p7d
  1.480, 1.439, 1.542. 2.245 failed all 6 runs. Reading: on these cards the split capacity is ≈ 2.0 req/s, and
  "20 users" is the protocol value of one session.
- **Anchor (SPEC 7.2):** at 1.0 req/s the median P95 TTFT_speech is 0.871 s (p7d) vs 0.947 s (p7c), 8 % lower. At
  2.245 p7d is 3–7 % lower than p7c (1.646–1.709 vs 1.736–1.770 s). So p7d's speech path is a little faster.
- **Mechanism (measured):** ASR compute is flat at every rate (P50 327–342 ms), because the ASR has its own GPU. The
  ASR *queue* grows (P95 ≈ 0.4 s at 1.0, ≈ 1.0 s at 2.0, ≈ 1.2 s at 2.245). The split placement is bound by the ASR
  server's queue (one utterance at a time), not by GPU sharing.
- **Scorecard (§8):** capacity in [1.5, 2.0), most likely 1.75–1.875 ✗ (2.0 by median, just above). The 1.0 anchor
  passes, P95 0.9–1.0 s ✓ (0.858–0.934).
- **Split ÷ co-located:** 20 (p7d) ÷ 2.7 (p7c, time-sliced) ≈ 7.4×, across two sessions with the anchor above; inside
  p7c alone ≥ 3.7× by protocol. Predicted 6–10× (§4). The analysis note states both.

### 9.3 TP=2 profiles: the window worked, the traces were lost

- All 6 runs (`p7d-l-fp16tp2-profile-r1`, `-r4`) completed with every request successful, so the bracketed window
  fixed p7b's deadlock. But **no trace was written** in any run.
- **Cause (from `server.log` and `profile_window.json`):** `/stop_profile` was acknowledged 12 ms after it was sent
  ("Profiler stopped."), and "Shutting down FastAPI HTTP server" was logged in the same second. In vLLM 0.7.3 the API sends the stop to the engine as a one-way
  message and answers at once. Each TP worker exports its trace afterwards. My runner stopped the server about 1 s
  later and killed that export. (P5/P6 windows closed mid-load, so the export ran while the load continued.)
- **Fix (tests first):** `trace_analysis.wait_for_trace_export`. After `/stop_profile`, the runner waits until one
  trace file per TP rank exists and none has grown for 15 s (timeout 20 min), and records it in
  `profile_window.json → export`. The stub vLLM now exports 2 s after acknowledging, which reproduced the loss on the
  Mac before the fix.
- These runs are kept and never used as latency points (their notes say "profiled run").
- They also show that the profiler costs latency. At 1 req/s the P95 TTFT was 1.60–1.66 s (strict FAIL), while
  unprofiled TP=2 passes far higher rates (90 users = 9 req/s, `p7b-l-fp16tp2-sweep`). vLLM 0.7.3 records Python
  stacks (`with_stack=True`).

### 9.4 Batch p7e (AC3 only): predictions

- **Configs:** `p7e-l-fp16tp2-profile-r1` (24 requests at 1 req/s, window ≈ 30 s) and `-r4` (40 at 4 req/s,
  ≈ 17 s). The traces are shorter than p7d's (42 s / 20 s), because each rank writes its own file, and P5's 2 s windows
  already gave 16–25 MB compressed traces (`p5b-fp16pc-profile`, `p5c-*-profile`).
- **Which all-reduce vLLM uses (prediction):** vLLM's own custom all-reduce, not NCCL. vLLM wrote a P2P access cache
  at start-up and logged no "custom allreduce is disabled" line. NCCL's SHM path is what the microbenchmark measured,
  so 89 µs per small all-reduce is an upper bound for vLLM's path.
- **Count:** 65 all-reduce kernels per forward on each rank (2 per layer × 32 layers, plus 1 for the vocab-parallel
  embedding).
- **Comm share:** §3.2's prediction stands (4–12 % of the forward span at 1 req/s; similar or lower at 4 req/s).
  With the measured microbenchmark, a range: 65 × (15–89 µs) ≈ 1.0–5.8 ms of a ~50 ms decode forward ≈ 2–12 %. The
  kernel time includes waiting for the slower rank, so the share reads high.
- **It does not explain all of the batch-1 gap:** TP=2's batch-1 TPOT is 51.2 ms against 35.2 ms of weight-read
  arithmetic (§7). Even 5.8 ms of all-reduce leaves ≈ 10 ms for something else (prediction: CPU-side launch and
  synchronisation between the two worker processes).
- **Export (prediction, rough):** 30–300 MB compressed per rank, 0.5–5 min per run.
- **Cost:** setup ≈ 15 min, pytest ≈ 6 min, sustained tests ×2 ≈ 5 min, 6 runs × ≈ 5 min ≈ 30 min: **≈ 1 GPU-h**.

## 10. p7e measured (AC3): comm share from rank 0, and why the batch cost 5.6 GPU-h

**Session p7e:** cards `GPU-3f4f1871` (device 0) and `GPU-9e3f7810` (device 1), commit `8e7d14d`.
- **Sustained test** (`p7e-roofs`), start / end:

  | Card | Start | End | Throttle |
  |---|---|---|---|
  | `GPU-3f4f1871` | 630 MHz | 585 MHz | power cap |
  | `GPU-9e3f7810` | 645 MHz | 615 MHz | power cap |

  Throughput: 30.6–32.4 TFLOP/s. Read roof 269.1–270.0 GB/s.
- **Kaggle pytest:** 587 passed, 6 skipped.
- **Kaggle account:** not recorded.

### 10.1 What the batch produced

| Series | Runs | Traces written | Requests |
|---|---|---|---|
| `p7e-l-fp16tp2-profile-r1` (1 req/s) | 3 | **rank 0 only**, in 2 of 3 runs (`20261114T200215-8e7d14d` 75.7 MB, `20261114T205006-8e7d14d` 70.5 MB); none in `20261114T202717-8e7d14d` | all succeeded, 4/4 measured |
| `p7e-l-fp16tp2-profile-r4` (4 req/s) | 3 | **none** | all succeeded, 20/20 measured |

Rank 1's trace never appeared. Every run waited the full 1200 s export timeout (`profile_window.json → export`).

### 10.2 Why the traces were lost and the batch ran 5.6 h (diagnosis from the run files)

**By log the steps took 20 256 s ≈ 5.6 GPU-h** (predicted ≈ 1):
- the r1 series took 4 354 s;
- the r4 series took 14 969 s.

**Evidence, per run (`gpu.csv`, `server.log`, `profile_window.json`):**
- **r1, all three runs.** Rank 1's GPU memory fell below 2 GB **30–39 s after `/stop_profile`**: the worker process
  was gone mid-export.
  - In two runs rank 0 lasted 107–123 s and its file was written.
  - In `20261114T202717-8e7d14d`, rank 0 also went at 29 s; `server.log` says "Engine process (pid 1811) died".
- **r4, all three runs.** The telemetry sampler runs at 10 Hz and went silent for up to **1 184 s** at a time (only
  605 samples per GPU over 6 027 s in `20261114T211450-8e7d14d`). The whole host stalled.
  - The vLLM worker was killed with exit code −9 at 22:57:29, 100 min after `/stop_profile`.
  - Only then did the runner continue. That added ≈ 80 min per run on top of the 20 min wait.

**Diagnosis (likely, not proven: the kernel log is not available):**
- The host ran out of RAM: 31 GB, no swap (`p7e-env.txt`).
- The likely cause is the torch profiler's export of a vLLM rank's trace with `with_stack=True`. Each rank builds its
  trace in host memory, and two ranks exported at the same time.
- With no swap, the kernel either OOM-killed a process (r1: −9 and "Engine process died") or thrashed on file-backed
  pages for many minutes before killing one (r4: a 10 Hz sampler starved for 20 min).
- The denser r4 window has more kernels per second, so its traces were probably larger (no r4 trace exists to
  check), which would fit the worse r4 outcome.
- P5/P6 single-GPU profiles exported fine: one process exported, not two.

**What I should have built in (lesson, no new run):**
- the export wait should give up as soon as the server's processes are gone;
- a profiled series should stop after its first failed export, not repeat the same failure three times.

These 5.6 GPU-h are the second large overrun caused by profiling TP=2 (p7b's deadlock was the first).

### 10.3 AC3 from rank 0's traces (1 req/s, `20261114T200215-8e7d14d` and `20261114T205006-8e7d14d`)

**Which all-reduce vLLM uses:**
- Every forward has **65 `vllm::cross_device_reduce_1stage` kernels**: vLLM's own custom all-reduce, not NCCL's.
- It also has **9 `ncclDevKernel_Broadcast` + 1 `ncclDevKernel_SendRecv`**. These are, most likely, vLLM's
  broadcast of the step's metadata and the gather of the vocab-parallel logits to rank 0.
- So `all_reduces_per_forward_median = 75` in `comm_share.json` counts **communication kernels**, not only
  all-reduces.
- HTA files the custom kernel under COMPUTATION, so HTA's own "COMMUNICATION 0.4 %" understates communication.
  `comm_share.json` counts it.

**Comm share per forward** (`hta/comm_share.json`, rank 0, medians, two runs):

| Forward kind | Forwards | Comm per forward | Forward span | Share (median) | Share of total time |
|---|---|---|---|---|---|
| decode | 505 / 507 | 1.97 / 1.61 ms | 40.6 / 40.1 ms | **4.7 % / 4.0 %** | 4.8 % / 4.0 % |
| mixed (prefill + decode) | 20 / 19 | 18.5 / 16.6 ms | 74.6 / 74.9 ms | 23.9 % / 21.1 % | 16.6 % / 9.4 % |
| prefill only | 4 / 4 | 18.1 / 24.5 ms | 69.8 / 89.8 ms | 20.6 % / 17.9 % | 3.3 % / 3.6 % |

**Decode forwards by batch size** (CUDA-graph batch from the attention kernel's grid). Medians of the two runs are
given as run 1 / run 2. These numbers come from `hta/forward_breakdown.csv`, plus a per-kernel-family split computed
from the traces in scratch; the evidence script will reproduce them.

| Batch | Forwards | Span | GEMM | Comm | Idle in span | Comm share |
|---|---|---|---|---|---|---|
| 1 | 169 / 169 | 37.2 / 36.5 ms | 29.6 / 29.4 ms | 1.37 / 1.23 ms | 4.1 / 4.1 ms | **3.7 % / 3.4 %** |
| 8 | 149 / 151 | 42.8 / 42.3 ms | 32.5 / 32.3 ms | 2.44 / 2.34 ms | 5.4 / 5.4 ms | 5.7 % / 5.5 % |

How the decode comm time splits (medians per forward, run 1 / run 2):

| Kernel family | Time per forward | Kernels per forward | Time per kernel |
|---|---|---|---|
| custom all-reduce | 1.78 / 1.48 ms | 65 | 27.4 / 22.8 µs |
| NCCL broadcast | 68 / 62 µs | 9 | |
| NCCL SendRecv | 70 / 66 µs | 1 | |

**vLLM's custom all-reduce against the NCCL microbenchmark** (`p7d-allreduce`, another session's cards):

| Message (tokens × 4096 × 2 B) | Custom all-reduce, kernel median | NCCL SHM (p7d) | Ratio |
|---|---|---|---|
| 8 KiB (1 token: batch-1 decode) | 10.3–12.2 µs | 88.9 µs | 7–9× faster |
| 32 KiB (4 tokens) | 18.1–21.5 µs | 85.7 µs | 4–5× faster |
| 1.77 MiB (226-token prefill) | 518–521 µs (3.6 GB/s) | 577 µs at 2 MiB (3.63 GB/s) | the same bandwidth |

**Reading:**
- For small messages, vLLM's one-stage P2P kernel avoids NCCL's protocol and launch latency.
- For large messages, both run on the same PCIe path through the host bridge (topology PHB) at ≈ 3.6 GB/s.
- Kernel time includes waiting for the other rank, so these are upper bounds on transfer time.

**The batch-1 forward in this session, on rank 0:**

| Part | Time |
|---|---|
| Forward span | 36.5–37.2 ms |
| GEMMs | 29.4–29.6 ms |
| Idle gaps inside the span | 4.1 ms |
| Communication | 1.2–1.4 ms |
| Attention + other | 1.8–2.0 ms |

- The GEMMs run at the read roof: 7.51 GiB (8.06 GB) per GPU ÷ 29.5 ms ≈ 273 GB/s, against the measured 270 GB/s.
- The idle time is 3× the communication time.

### 10.4 A session effect in TP=2 low-load TPOT (observation, unexplained)

| Session, cards | Series | TPOT P50 | ITL P50 |
|---|---|---|---|
| p7b, `9ece4097` + `f00129c2` | `p7b-l-fp16tp2-svc` (back to back, no profiler) | 51.2–51.5 ms | 50.8–50.9 ms |
| p7d, `2545544d` + `0ed66512` | `p7d-l-fp16tp2-profile-r1` (1 req/s, profiler on) | 45.0–46.1 ms | 42.9–43.5 ms |
| p7e, `3f4f1871` + `9e3f7810` | `p7e-l-fp16tp2-profile-r1` (1 req/s, profiler on) | 38.9–39.4 ms | 37.7–38.6 ms |

- p7e is the fastest of the three even with the profiler on.
- The GPU side cannot explain this. Each session's read roof is 269.5–270.0 GB/s and its sustained clocks are
  570–645 MHz.
- **Hypothesis:** the per-step host work differs between Kaggle VMs (two worker processes, a shared-memory broadcast
  and a launch per step). The idle gaps inside a forward (4.1 ms here) are where it would show.
- **This cannot be tested from our files:** `env.txt` does not record the host CPU (no `lscpu`). The analysis note
  must disclose it when it compares TP=2's batch-1 TPOT across sessions.

### 10.5 Scorecard against §9.4

| Prediction | Measured | Verdict |
|---|---|---|
| vLLM uses its custom all-reduce, not NCCL | `cross_device_reduce_1stage`, 65 per forward | ✓ |
| 65 all-reduce kernels per forward | 65, plus 10 NCCL broadcast/SendRecv kernels I did not predict | ✓ (all-reduce); ✗ (missed the 10) |
| Decode comm share 2–12 % (4–12 % from §3.2) at 1 req/s | 4.0–4.7 % (median), 3.4–3.7 % at batch 1 | ✓ |
| 1.0–5.8 ms of all-reduce per decode forward | 1.2–2.0 ms (all comm kernels) | ✓ (low end) |
| Small all-reduce 15–89 µs | 10–12 µs at 8 KiB | ✗ (faster than the range) |
| Comm share at 4 req/s similar or lower | not measured (no r4 trace) | — |
| Comm does not explain the batch-1 gap; the rest is CPU-side | In this session the batch-1 TPOT is 39 ms, not 51 ms. Of the 37 ms forward, idle gaps are 4.1 ms vs 1.3 ms comm. The 51.2 ms (p7b) was not reproduced. | partly ✓ (idle > comm); the gap itself is session-dependent (§10.4) |
| Export 30–300 MB per rank, 0.5–5 min | 70.5–75.7 MB (rank 0); rank 1 never finished | ✓ (size); ✗ (the export killed the processes) |
| ≈ 1 GPU-h | ≈ 5.6 by log | ✗ |

**What AC3 now rests on:**
- rank 0's traces only, from two runs at 1 req/s (decode batch 1–8);
- no 4 req/s trace;
- no rank-1 trace.

Rank 1 runs the same kernels, and its all-reduce waits on rank 0, so its share should be similar. That is a
prediction, not a measurement.

**H6:** already refuted on capacity by AC2 (TP=2 90 users vs 2 × INT4 32 users, §7). AC3 adds the mechanism side.
Communication costs TP=2 only 3–6 % of a decode step. The 16 GB of FP16 weights do not fit on one T4, and split
across two each GPU reads half per step (29.5 ms of GEMM at the read roof). That split is the gain, and the
all-reduce takes back very little of it.
