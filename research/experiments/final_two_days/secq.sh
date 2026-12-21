#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export SDIR=strip_y1 STHR=0.2 THK=15
for s in 4 8 16; do (RKX=',"sec":'$s THX=',"sec":'$s bash $X/krun5.sh SC$s 0.02 0.18 8.2 0.5) & sleep 2; done; wait; echo "$(date -u +%H:%M:%S) SECQ DONE"
