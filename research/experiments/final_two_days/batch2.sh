#!/usr/bin/env bash
# 12-19 batch 2: isolated-row strokes; member-union / member-intersection geometry under the production strokes (b12)
set -uo pipefail
W=/workspace/rogii/work; cd $W; G=/workspace/scratch/g1; X=/workspace/scratch/fx; F=/workspace/scratch/fs/s52a_1; Z=$F/mval/d
I='"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0'
D='"max_jump":256.0,"max_gap":8'
export SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0
G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f LOG=$X/batch2.log bash cpu.sh 8 $G/variants_g1.py "[{\"tag\":\"V_iso\",$I,\"iso\":true,\"dec\":{$D}}]"
for geo in union_p inter_p; do
  O=$F/mval_$geo/d
  LOG=$X/merge_$geo.log bash cpu.sh 8 tools/merge_dumps.py $O "{\"f_min\":0.6,\"views\":[1, 1, 1, 1, 1, 1],\"rep\":\"first\",\"geo\":\"$geo\"}" $F/val_0 $F/val_1 $F/val_2 $F/val_3 $F/val_4 $F/val_5
  G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$O G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f LOG=$X/batch2.log bash cpu.sh 8 $G/variants_g1.py "[{\"tag\":\"V_geo_$geo\",$I,\"dec\":{$D}}]"
done
echo "$(date -u +%H:%M:%S) BATCH2 DONE"
