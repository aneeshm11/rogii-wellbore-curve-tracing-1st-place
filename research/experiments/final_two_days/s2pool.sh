#!/usr/bin/env bash
# s2pool.sh <name> '<cfg>' : five folds (two at a time), join, fusion of the six members on b12 at 75 and 100 %
cd /workspace/rogii/work; X=/workspace/scratch/fx; K=/workspace/scratch/pkg; N=$1; C=$2; export MIN_PROB=0 SUB_NDIGITS=1
for g in "0 1 2" "3 4"; do for k in $g; do LOG=$X/s2pool_${N}_$k.log bash cpu.sh 8 $X/s2pool.py val $N $k "$C" & sleep 1; done; wait; done
LOG=$X/s2pool_${N}_join.log bash cpu.sh 4 $X/s2pool.py join $N; grep -h "pooled" $X/s2pool_${N}_join.log | cut -c1-200
for c in ${COLS:-q100 q75}; do F=$K/mf_${N}_$c.txt; grep -v "^#" $K/mf_s52a_1.txt | awk -F'|' -v c=$c -v t=cands_s2q_$N.parquet 'BEGIN{OFS="|"} {$3=t; $4=c; print}' > $F; (NAME=dl_${N}_$c MF=$F TAU=0.35,0.4 ONLYVAL=1 bash $K/fuse_final.sh > $X/fz_${N}_$c.out 2>&1) & sleep 3; done; wait
for c in ${COLS:-q100 q75}; do echo "$N $c: $(grep -h '^\[fused' logs/fs_dl_${N}_$c.log | cut -c1-190)"; done; echo "$(date -u +%H:%M:%S) POOL $N DONE"
