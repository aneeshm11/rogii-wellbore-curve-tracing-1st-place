#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export MIN_PROB=0 SUB_NDIGITS=1
until grep -q "S2HPS DONE" $X/s2hps.out; do sleep 5; done
for i in 0 1 2; do LOG=$X/s2big_$i.log bash cpu.sh 8 $X/s2big.py $i/3 & sleep 2; done; wait; echo "$(date -u +%H:%M:%S) S2BIG DONE"
