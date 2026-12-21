#!/usr/bin/env bash
# censheet.sh <tag of the frame> <out png> <cols> <rows per tile> <wid> ...
cd /workspace/rogii/work; X=/workspace/scratch/fx; T=$1; O=$2; shift 2; rm -f $X/vc_$T.log
SOL_PATH=$X/sol_x09.parquet G1_PRED=/workspace/scratch/fs/x09_$T G1_TABLE=$X/km_x09_$T.parquet G1_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/vc_$T.log bash cpu.sh 6 $X/viz_cen.py $O "$@"; tail -n 1 $X/vc_$T.log | cut -c1-200
