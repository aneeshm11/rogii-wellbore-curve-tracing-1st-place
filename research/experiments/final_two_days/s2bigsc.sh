#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export MIN_PROB=0 SUB_NDIGITS=1
until grep -q "PRODNEW DONE" $X/prodnew.out; do sleep 4; done
for v in wells_sqrt x_wells_sqrt_col_0.3; do LOG=$X/s2bigsc_$v.log bash cpu.sh 8 $X/s2bigsc.py $v & sleep 2; done; wait; echo "$(date -u +%H:%M:%S) S2BIGSC DONE"
