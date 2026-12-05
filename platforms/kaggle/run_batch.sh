#!/usr/bin/env bash
# Run one batch of experiments on Kaggle (P3-AC1). Usage, from the cloned repo in a notebook cell:
#   bash platforms/kaggle/run_batch.sh platforms/kaggle/batches/p3a.txt
# A batch file holds one `llmserve` command per line (without the word `llmserve`); `#` starts a comment; a line
# starting with `!` is a shell command (e.g. `!bash platforms/kaggle/vllm_probe.sh`). Each line runs in order; a
# failing line is logged and the batch continues, so one failure does not waste the GPU session. At the end
# everything new under results/ is zipped to /kaggle/working/<batch>.zip (profiler traces go to a separate
# <batch>-traces.zip: download it only if needed; traces are never committed).
set -uo pipefail
BATCH=${1:?usage: run_batch.sh <batch file>}
BATCH=$(cd "$(dirname "$BATCH")" 2>/dev/null && pwd)/$(basename "$BATCH")
[ -f "$BATCH" ] || { echo "batch file not found: $1"; exit 1; }
cd "$(dirname "$0")/../.."
NAME=$(basename "$BATCH" .txt)
OUT=${OUT:-/kaggle/working}
LOGDIR=results/kaggle-logs
mkdir -p "$LOGDIR"
LOG="$LOGDIR/$NAME-$(date -u +%Y%m%dT%H%M%S).log"
export ENV_TXT="$LOGDIR/$NAME-env.txt"
export BATCH  # setup.sh builds the vLLM venv only for batches containing the line "# needs-vllm"
touch /tmp/batch-start
# the token is read with Kaggle's own Python (it has kaggle_secrets), before the venv is put first on PATH
[ -n "${HF_TOKEN:-}" ] || HF_TOKEN=$(python3 -c "from kaggle_secrets import UserSecretsClient as U; print(U().get_secret('HF_TOKEN'))" 2>/dev/null || true)
export HF_TOKEN
bash platforms/kaggle/setup.sh 2>&1 | tee -a "$LOG"
if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "setup failed: see $LOG" | tee -a "$LOG"; exit 1; fi
export PATH="$PWD/.venv/bin:$PATH" TOKENIZERS_PARALLELISM=false
# P7 (2 GPUs): CUDA ordinals in PCI bus order, the order of NVML / nvidia-smi indices, so "cuda:1" in a config, the
# telemetry's device "1" and meta.json's gpu_uuids[1] are the same card (CUDA's default order is FASTEST_FIRST)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
status=()
while IFS= read -r line || [ -n "$line" ]; do
  # strip the comment and surrounding whitespace in pure bash (xargs would also strip quotes: P4 batch A lost
  # the quotes of `-k "not server"`)
  line="${line%%#*}"; line="${line#"${line%%[![:space:]]*}"}"; line="${line%"${line##*[![:space:]]}"}"
  [ -z "$line" ] && continue
  echo "==== $(date -u +%H:%M:%S) $line" | tee -a "$LOG"
  t0=$(date +%s)
  if [[ "$line" == !* ]]; then
    # pipefail: `cmd | tail` reports cmd's failure (batch A's smoke line failed with rc=0)
    bash -o pipefail -c "${line:1}" 2>&1 | tee -a "$LOG"; rc=${PIPESTATUS[0]}
  else
    python -u -m llmserve.cli $line 2>&1 | tee -a "$LOG"; rc=${PIPESTATUS[0]}
  fi
  status+=("rc=$rc $(( $(date +%s) - t0 ))s  $line")
done < "$BATCH"
echo "==== batch $NAME summary" | tee -a "$LOG"
printf '%s\n' "${status[@]}" | tee -a "$LOG"
nvidia-smi --query-gpu=name,memory.used --format=csv | tee -a "$LOG"
rm -f "$OUT/$NAME.zip" "$OUT/$NAME-traces.zip"
# new or changed files under results/ (run dirs, aggregates, replay files, traces, logs), traces excluded
find results -newer /tmp/batch-start -type f ! -path 'results/*/*/traces/*' | zip -q "$OUT/$NAME.zip" -@
zip -q "$OUT/$NAME.zip" results/runs_index.csv "$LOG" "$ENV_TXT"
find results -path 'results/*/*/traces/*' -type f | zip -q "$OUT/$NAME-traces.zip" -@ 2>/dev/null || true
echo "==== done: download $OUT/$NAME.zip (Output panel)" | tee -a "$LOG"
