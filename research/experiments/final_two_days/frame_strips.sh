#!/usr/bin/env bash
# bash frame_strips.sh <tag> <rescored dump dir> <solution parquet>     kept-curve frame of one model -> pairs with the annotation -> strip table fx/strip_tab_<tag>
set -uo pipefail
cd /workspace/rogii/work; X=/workspace/scratch/fx; T=$1; export SOL_PATH=$3 RD_DIR=$X/rd_$T G1_PRED=$2 G1_TABLE=$X/km_$T.parquet G1_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0
[ -e $X/km_$T.parquet ] || { LOG=$X/km_$T.log bash cpu.sh 8 $X/km_from_dump.py $2 $X/km_$T.parquet; tail -1 $X/km_$T.log; }
[ -e $X/rd_$T/pairs.parquet ] || { LOG=$X/rd_$T.log bash cpu.sh 9 $X/rowdiag.py $X/rd_$T; grep wells $X/rd_$T.log | tail -1 | cut -c1-200; }
for i in 0 1 2; do LOG=$X/st_${T}_$i.log bash cpu.sh 9 $X/strip_tab5.py val $X/strip_tab_$T $i/3 & sleep 1; done; wait; grep -h shard $X/st_${T}_?.log | cut -c1-200; echo "$(date -u +%H:%M:%S) FRAME $T DONE"
