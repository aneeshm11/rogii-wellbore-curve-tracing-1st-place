#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export MIN_PROB=0 SUB_NDIGITS=1
for k in 0 1 2; do LOG=$X/s2delta_$k.log bash cpu.sh 8 $X/s2delta.py val $k & sleep 2; done; wait
for k in 3 4; do LOG=$X/s2delta_$k.log bash cpu.sh 8 $X/s2delta.py val $k & sleep 2; done; wait
LOG=$X/s2delta_join.log bash cpu.sh 4 $X/s2delta.py join; echo "$(date -u +%H:%M:%S) S2DELTA DONE"
