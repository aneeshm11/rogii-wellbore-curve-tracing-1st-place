#!/usr/bin/env bash
# 12-19: wait for GPU 2 to be released by its current job, then start my GPU host process and the i02_s201 training at once.
set -uo pipefail
G=2; TAG="gpu-host-2"; L=/workspace/launch.sh; RUN=/workspace/rogii/work/runs/i02_s201/run.py
ok=0; end=$(( $(date +%s) + 10800 ))
while [ $(date +%s) -lt $end ]; do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G 2>/dev/null | tr -d ' ')
  if [ -n "$u" ] && [ "$u" -lt 1500 ]; then ok=$((ok + 1)); else ok=0; fi
  if [ $ok -ge 2 ]; then
    echo "$(date -u '+%H:%M:%S') GPU $G free (${u} MiB) -> starting host"
    bash $L $G "$TAG"; rc=$?
    echo "$(date -u '+%H:%M:%S') host rc $rc"
    if [ $rc -eq 0 ]; then
      nohup bash $L $G "$TAG" $RUN > /workspace/scratch/gpu2/qsub_i02.out 2>&1 &
      echo "$(date -u '+%H:%M:%S') submitted i02_s201 (qsub pid $!)"
      sleep 60; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i $G
      tail -3 /workspace/rogii/work/runs/i02_s201/train.log 2>/dev/null | cut -c1-200
      echo "$(date -u '+%H:%M:%S') GRAB DONE"; exit 0
    fi
    ok=0
  fi
  sleep 2
done
echo "$(date -u '+%H:%M:%S') GRAB TIMEOUT: GPU $G was never free"
