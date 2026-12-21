#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export MIN_PROB=0 SUB_NDIGITS=1
for i in 0 1 2; do LOG=$X/s2hp_$i.log bash cpu.sh 8 $X/s2hp.py $i/3 & sleep 2; done; wait; echo "$(date -u +%H:%M:%S) S2HP DONE"
