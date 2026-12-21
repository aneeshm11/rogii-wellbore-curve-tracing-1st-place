#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export SOL_PATH=$X/sol_x09.parquet G1_PRED=/workspace/scratch/fs/x09_own G1_TABLE=$X/km_x09_own.parquet G1_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0
for i in 0 1; do LOG=$X/jt9_$i.log bash cpu.sh 9 $X/join_tab9.py $X/join_tab_x09 1499 $i/2 & sleep 2; done; wait; echo "$(date -u +%H:%M:%S) JT9 DONE"
