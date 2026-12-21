#!/usr/bin/env bash
# the evaluations of x09_eval.py, five at a time (4 threads each)
cd /workspace/rogii/work; X=/workspace/scratch/fx; rm -f $X/x09_ev_*.log; n=0
for t in std wide; do for c in old all; do for s in 1 2 3 4 5 6; do LOG=$X/x09_ev_$s$c$t.log timeout 1500 bash cpu.sh 4 $X/x09_eval.py $s $c $t > /dev/null 2>&1 & n=$((n+1)); [ $((n % 5)) -eq 0 ] && wait; done; done; done; wait
for t in std wide; do grep -h "perfect choice" $X/x09_ev_1old$t.log; for s in 1 2 3 4 5 6; do for c in old all; do grep -v -i warn $X/x09_ev_$s$c$t.log | grep -v "perfect choice"; done; done; done
