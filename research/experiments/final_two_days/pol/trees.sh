#!/usr/bin/env bash
cd /workspace/rogii/work; P0=/workspace/scratch/fx/pol
LOG=$P0/prep.log bash cpu.sh 6 $P0/prep.py
for v in g ge; do for f in 0 1 2; do LOG=$P0/${v}_$f.log bash cpu.sh 8 $P0/trees.py $v $f & sleep 2; done; wait; for f in 3 4; do LOG=$P0/${v}_$f.log bash cpu.sh 8 $P0/trees.py $v $f & sleep 2; done; wait; done; echo "$(date -u +%H:%M:%S) TREES DONE"
