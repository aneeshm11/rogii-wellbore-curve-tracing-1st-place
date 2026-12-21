#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export MIN_PROB=0 SUB_NDIGITS=1
for g in "base with_the_4_misplaced_wells wells_sqrt" "bag_wells_8_col_0.3_400 columns_0.3 250_trees"; do for v in $g; do LOG=$X/s2hps_$v.log bash cpu.sh 8 $X/s2hps.py $v 0.35,0.4,0.45 & sleep 1; done; wait; done; echo "$(date -u +%H:%M:%S) S2HPS DONE"
