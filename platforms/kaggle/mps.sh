#!/usr/bin/env bash
# CUDA MPS (Multi-Process Service) for P7-AC5's COULD variant: ASR and LLM co-located on one T4 with SPATIAL sharing
# (kernels of both processes can run on the GPU at the same time) instead of time-slicing between two CUDA contexts.
#   bash platforms/kaggle/mps.sh probe   # start the daemon, run 2 CUDA processes through it, report, stop; never fails the batch
#   bash platforms/kaggle/mps.sh start   # start the control daemon (exit 1 if it cannot run here)
#   bash platforms/kaggle/mps.sh stop
#   bash platforms/kaggle/mps.sh status  # exit 0 iff a control daemon answers
# Defaults: pipe/log dirs /tmp/nvidia-mps and /tmp/nvidia-log (every CUDA process of this user then goes through MPS).
# The probe's report goes to results/kaggle-logs/mps-probe-<UTC>.txt (committed with the batch zip).
set -uo pipefail
cd "$(dirname "$0")/../.."
export CUDA_MPS_PIPE_DIRECTORY=${CUDA_MPS_PIPE_DIRECTORY:-/tmp/nvidia-mps}
export CUDA_MPS_LOG_DIRECTORY=${CUDA_MPS_LOG_DIRECTORY:-/tmp/nvidia-log}
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

status() { echo get_server_list | nvidia-cuda-mps-control >/dev/null 2>&1; }

start() {
  command -v nvidia-cuda-mps-control >/dev/null || { echo "MPS: nvidia-cuda-mps-control not found in this container"; return 1; }
  status && { echo "MPS: control daemon already running"; return 0; }
  # MPS serves the GPUs visible to the daemon: GPU 0 only (the co-located placement's GPU)
  CUDA_VISIBLE_DEVICES=${MPS_GPUS:-0} nvidia-cuda-mps-control -d || { echo "MPS: daemon failed to start"; return 1; }
  sleep 1
  status || { echo "MPS: daemon started but does not answer"; return 1; }
  echo "MPS: control daemon up (pipe $CUDA_MPS_PIPE_DIRECTORY, GPUs ${MPS_GPUS:-0})"
}

stop() { status && echo quit | nvidia-cuda-mps-control; sleep 1; status && echo "MPS: still running" || echo "MPS: stopped"; }

probe() {
  out="results/kaggle-logs/mps-probe-$(date -u +%Y%m%dT%H%M%S).txt"
  mkdir -p results/kaggle-logs
  {
    echo "== date"; date -u +%Y-%m-%dT%H:%M:%SZ
    echo "== which nvidia-cuda-mps-control"; command -v nvidia-cuda-mps-control || echo "not found"
    echo "== compute mode"; nvidia-smi --query-gpu=index,compute_mode --format=csv,noheader
    echo "== id"; id
    echo "== start"; start; rc=$?
    if [ $rc -eq 0 ]; then
      echo "== two CUDA client processes (FP16 matmul each), then the server list"
      for k in 1 2; do
        CUDA_VISIBLE_DEVICES=0 .venv/bin/python -c "import torch,time; a=torch.randn(2048,2048,device='cuda',dtype=torch.half); [a@a for _ in range(50)]; torch.cuda.synchronize(); time.sleep(3); print('client $k ok')" &
      done
      sleep 2; echo get_server_list | nvidia-cuda-mps-control; wait
      echo "== mps log tail"; tail -20 "$CUDA_MPS_LOG_DIRECTORY/control.log" 2>/dev/null
      stop
      echo "RESULT: MPS usable"
    else
      echo "RESULT: MPS not usable here (rc=$rc)"
    fi
  } 2>&1 | tee "$out"
  return 0
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  status) status && echo "MPS: running" || { echo "MPS: not running"; exit 1; } ;;
  probe) probe ;;
  *) echo "usage: $0 probe|start|stop|status"; exit 2 ;;
esac
