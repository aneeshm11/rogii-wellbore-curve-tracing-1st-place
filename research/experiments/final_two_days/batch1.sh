#!/usr/bin/env bash
# 12-19 batch 1: decode / hedge variants under the production strokes (per-mode frame, b12, official metric)
set -uo pipefail
W=/workspace/rogii/work; cd $W; G=/workspace/scratch/g1; X=/workspace/scratch/fx; Z=/workspace/scratch/fs/s52a_1/mval/d
export G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0
I='"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0'
D='"max_jump":256.0,"max_gap":8'
SPECS="[{\"tag\":\"V_padm1\",$I,\"dec\":{$D,\"sweep_pad\":-1.0}},
 {\"tag\":\"V_padm05\",$I,\"dec\":{$D,\"sweep_pad\":-0.5}},
 {\"tag\":\"V_padp05\",$I,\"dec\":{$D,\"sweep_pad\":0.5}},
 {\"tag\":\"V_padp1\",$I,\"dec\":{$D,\"sweep_pad\":1.0}},
 {\"tag\":\"V_wide25\",$I,\"dec\":{$D,\"wide\":2.5}},
 {\"tag\":\"V_wide4\",$I,\"dec\":{$D,\"wide\":4.0}},
 {\"tag\":\"V_xc2\",\"kind\":\"combo\",\"auto_K\":true,\"dec\":{$D},\"mods\":[{\"kind\":\"xcopy\",\"dx\":2.0},{$I}]},
 {\"tag\":\"V_xc3\",\"kind\":\"combo\",\"auto_K\":true,\"dec\":{$D},\"mods\":[{\"kind\":\"xcopy\",\"dx\":3.0},{$I}]},
 {\"tag\":\"V_simp05\",$I,\"dec\":{$D,\"simplify\":0.5}},
 {\"tag\":\"V_simp15\",$I,\"dec\":{$D,\"simplify\":1.5}}]"
LOG=$X/batch1.log bash cpu.sh 8 $G/variants_g1.py "$SPECS"
echo "$(date -u +%H:%M:%S) BATCH1 DONE"
