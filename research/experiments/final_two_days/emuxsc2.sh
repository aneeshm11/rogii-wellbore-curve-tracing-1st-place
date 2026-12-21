#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export MIN_PROB=0 SUB_NDIGITS=1
for m in x06 x09; do LOG=$X/emuxsc2_$m.log bash cpu.sh 9 $X/emuxsc2.py $m mix75 & sleep 2; done; wait; echo "$(date -u +%H:%M:%S) TYPE THRESHOLDS DONE"
