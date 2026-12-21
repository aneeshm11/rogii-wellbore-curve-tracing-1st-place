#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; rm -f $X/cn_?.log
for i in 0 1 2; do SOL_PATH=$X/sol_x09.parquet G1_PRED=/workspace/scratch/fs/x09_new G1_TABLE=$X/km_x09.parquet G1_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/cn_$i.log bash cpu.sh 8 $X/census.py $X/census_x09.parquet $i/3 & sleep .5; done; wait; echo "$(date -u +%H:%M:%S) CENSUS DONE"
