#!/usr/bin/env bash
# events for the session monitor: GPU idle alarms, training errors, queue lines, verification-run failures, a status line every 15 minutes
U=/workspace/scratch/gpu2/usage.log; Q=/workspace/scratch/gpu2/gpu_x09.log; V=/workspace/scratch/repro_run/final_s75.log; V2=/workspace/scratch/repro_run/final_s92.log; C=/workspace/scratch/fx/x09_chain.log; T=$(ls -t /workspace/rogii/work/runs/x0*_s30*/train.log | head -1)
touch $V2 $C; n=$(wc -l < $U); q=$(wc -l < $Q); v=$(wc -l < $V); v2=$(wc -l < $V2); c=$(wc -l < $C); i=0
while true; do
  k=$(wc -l < $U); [ "$k" -gt "$n" ] && { sed -n "$((n+1)),${k}p" $U | grep --line-buffered "ALERT" | cut -c1-160; n=$k; }
  k=$(wc -l < $Q); [ "$k" -gt "$q" ] && { sed -n "$((q+1)),${k}p" $Q | cut -c1-200; q=$k; }
  k=$(wc -l < $V); [ "$k" -gt "$v" ] && { sed -n "$((v+1)),${k}p" $V | grep --line-buffered -E "FAILED|Error|done in|NOTEBOOK DONE" | cut -c1-160 | sed 's/^/s75: /'; v=$k; }
  k=$(wc -l < $V2); [ "$k" -gt "$v2" ] && { sed -n "$((v2+1)),${k}p" $V2 | grep --line-buffered -E "FAILED|Error|done in|NOTEBOOK DONE" | cut -c1-160 | sed 's/^/package: /'; v2=$k; }
  k=$(wc -l < $C); [ "$k" -gt "$c" ] && { sed -n "$((c+1)),${k}p" $C | cut -c1-200 | sed 's/^/chain: /'; c=$k; }
  tail -3 $T | grep -E "EXCEPTION|Traceback|out of memory" | head -1 | cut -c1-200
  i=$((i+1)); [ $((i % 15)) -eq 0 ] && echo "status: $(tail -1 $U | cut -c1-100)"
  sleep 60
done
