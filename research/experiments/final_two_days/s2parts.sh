#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export MIN_PROB=0 SUB_NDIGITS=1
r() { LOG=$X/s2p_$3_$1.log bash cpu.sh 8 $X/s2parts.py $1 $2 $3; }
r b09 b12 one & sleep 2; r b10 b12 one & sleep 2; r b11 b12 one & wait
r b09 b10,b11,b12 all & sleep 2; r b10 b09,b11,b12 all & sleep 2; r b11 b09,b10,b12 all & wait
echo "$(date -u +%H:%M:%S) S2PARTS DONE"
