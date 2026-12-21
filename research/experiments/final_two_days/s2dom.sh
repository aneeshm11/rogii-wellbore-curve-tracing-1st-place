#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export MIN_PROB=0 SUB_NDIGITS=1
for q in "own 0 0" "flag 1 1" "flag04 0.4 1"; do set -- $q; LOG=$X/s2dom_$1.log bash cpu.sh 8 $X/s2dom.py s28s_d10t $1 $2 $3 & sleep 4; done; wait; echo "$(date -u +%H:%M:%S) S2DOM DONE"
