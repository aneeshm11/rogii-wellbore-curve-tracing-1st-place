#!/usr/bin/env bash
# 12-19 batch 3: where does test adaptation help? per-mode table choice under the production strokes (b12)
set -uo pipefail
W=/workspace/rogii/work; cd $W; G=/workspace/scratch/g1; X=/workspace/scratch/fx; Z=/workspace/scratch/fs/s52a_1/mval/d
I='"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0'
D='"max_jump":256.0,"max_gap":8'
export SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0
LOG=$X/batch3.log bash cpu.sh 8 $G/variants_g1.py "[{\"tag\":\"M_s24_all\",$I,\"dec\":{$D}}]"
G1_ALT_MODES=rgb,rgba,pal,gray,bw G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f LOG=$X/batch3.log bash cpu.sh 8 $G/variants_g1.py "[{\"tag\":\"M_adapt_all\",$I,\"dec\":{$D}}]"
G1_ALT_MODES=rgb,rgba,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f LOG=$X/batch3.log bash cpu.sh 8 $G/variants_g1.py "[{\"tag\":\"M_pal_s24\",$I,\"dec\":{$D}}]"
echo "$(date -u +%H:%M:%S) BATCH3 DONE"
