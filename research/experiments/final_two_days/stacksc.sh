#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export MIN_PROB=0 SUB_NDIGITS=1
for v in stackmean stack15; do LOG=$X/s2bigsc_$v.log bash cpu.sh 8 $X/s2bigsc.py $v & sleep 2; done; wait; echo "$(date -u +%H:%M:%S) STACKSC DONE"
