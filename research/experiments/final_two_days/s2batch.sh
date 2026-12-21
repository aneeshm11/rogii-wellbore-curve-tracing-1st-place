#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export MIN_PROB=0 SUB_NDIGITS=1
for p in b11 b09; do for v in b12_i02 other_parts_390 same_part_cv other_parts_all all_plus_b12; do LOG=$X/sb_${p}_$v.log bash cpu.sh 8 $X/s2batch.py $p $v > /dev/null 2>&1 & sleep 3; done; wait; done; grep -h "training wells" $X/sb_b*_*.log | cut -c1-260; echo "$(date -u +%H:%M:%S) S2BATCH DONE"
