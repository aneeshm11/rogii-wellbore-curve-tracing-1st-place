#!/usr/bin/env bash
set -uo pipefail
W=/workspace/rogii/work; cd $W; G=/workspace/scratch/g1; X=/workspace/scratch/fx; Z=/workspace/scratch/fs/s52a_1/mval/d
export G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0
B='{"tag":"PM_j256","kind":"infl","K":0,"dec":{"max_jump":256.0,"max_gap":8}}'
S='{"tag":"PM_K35","kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0,"dec":{"max_jump":256.0,"max_gap":8}}'
LOG=$X/decomp_base.log bash cpu.sh 8 $G/decomp.py "$B" $X/dc_base &
LOG=$X/decomp_k35.log bash cpu.sh 8 $G/decomp.py "$S" $X/dc_k35 &
wait
grep -v -i warn $X/decomp_base.log | tail -12; grep -v -i warn $X/decomp_k35.log | tail -12
