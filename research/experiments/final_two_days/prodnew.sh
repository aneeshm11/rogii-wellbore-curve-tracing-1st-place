#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export MIN_PROB=0 SUB_NDIGITS=1
LOG=$X/prodnew_fit.log bash cpu.sh 8 $X/prodnew.py fit; for g in "six large" "mix50 mix75"; do for c in $g; do LOG=$X/prodnew_$c.log bash cpu.sh 8 $X/prodnew.py score $c & sleep 2; done; wait; done; echo "$(date -u +%H:%M:%S) PRODNEW DONE"
