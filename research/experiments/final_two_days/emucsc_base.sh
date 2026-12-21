#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export MIN_PROB=0 SUB_NDIGITS=1
for m in x06 x09; do LOG=$X/emucsc_${m}_without.log bash cpu.sh 8 $X/emucsc.py $m without & sleep 2; done; wait; echo "$(date -u +%H:%M:%S) EMUCSC BASE DONE"
