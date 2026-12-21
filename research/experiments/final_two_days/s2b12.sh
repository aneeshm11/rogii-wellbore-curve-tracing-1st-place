#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export MIN_PROB=0 SUB_NDIGITS=1
for v in own_cv others_all others_390_s1; do LOG=$X/s2b12_$v.log bash cpu.sh 8 $X/s2b12.py $v & sleep 2; done; wait
for v in all_plus_own others_390_s2 others_390_s3; do LOG=$X/s2b12_$v.log bash cpu.sh 8 $X/s2b12.py $v & sleep 2; done; wait
echo "$(date -u +%H:%M:%S) S2B12 DONE"
