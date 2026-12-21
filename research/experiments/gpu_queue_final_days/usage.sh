#!/usr/bin/env bash
# 12-19: live usage log of GPU 2 (one line per minute) with an idle alarm; runs until 12-20 16:40 UTC.
G=2; X=/workspace/scratch/gpu2; R=/workspace/rogii/work/runs; idle=0
end=$(date -d "2026-12-20 16:40:00 UTC" +%s)
while [ $(date +%s) -lt $end ]; do
  s=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -i $G 2>/dev/null | tr -d ' ')
  u=${s%%,*}; m=${s##*,}
  mine=$(nvidia-smi --query-compute-apps=pid,used_memory,name --format=csv,noheader 2>/dev/null | grep -c "Worker_W2R")
  last=$(ls -t $R/i0*_s2*/train.log $R/x09_s301/train.log $R/x06_s302/train.log 2>/dev/null | head -1); step=$(tail -1 "$last" 2>/dev/null | grep -o "step [0-9]*/[0-9]*" | tail -1)
  echo "$(date -u '+%m-%d %H:%M:%S') util ${u}% mem ${m} MiB mine ${mine} | $(basename $(dirname "$last" 2>/dev/null) 2>/dev/null) ${step}" >> $X/usage.log
  if [ -n "$u" ] && [ "$u" -lt 15 ]; then idle=$((idle + 1)); else idle=0; fi
  if [ $idle -eq 4 ] || { [ $idle -gt 4 ] && [ $((idle % 10)) -eq 0 ]; }; then echo "$(date -u '+%m-%d %H:%M:%S') ALERT GPU $G idle for ${idle} min (util ${u}%, mem ${m} MiB, my processes ${mine})" >> $X/usage.log; fi
  sleep 60
done
