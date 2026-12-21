#!/usr/bin/env bash
# 12-19 batch 4: stroke rows by width band (read per scan type), under the production configuration (b12, K3.5 j256, per-mode tables)
set -uo pipefail
W=/workspace/rogii/work; cd $W; G=/workspace/scratch/g1; X=/workspace/scratch/fx; Z=/workspace/scratch/fs/s52a_1/mval/d
I='"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0'
D='"max_jump":256.0,"max_gap":8'
export SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f
LOG=$X/batch4.log bash cpu.sh 8 $G/variants_g1.py "[{\"tag\":\"W_max12\",$I,\"rw_max\":12,\"dec\":{$D}},{\"tag\":\"W_max24\",$I,\"rw_max\":24,\"dec\":{$D}},{\"tag\":\"W_max48\",$I,\"rw_max\":48,\"dec\":{$D}},{\"tag\":\"W_min6\",$I,\"rw_min\":6,\"dec\":{$D}},{\"tag\":\"W_6_24\",$I,\"rw_min\":6,\"rw_max\":24,\"dec\":{$D}},{\"tag\":\"W_even\",$I,\"pick\":\"even\",\"dec\":{$D}}]"
echo "$(date -u +%H:%M:%S) BATCH4 DONE"
