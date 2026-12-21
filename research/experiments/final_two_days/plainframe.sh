#!/usr/bin/env bash
# plainframe.sh <tag> <s52 mval dir> <s24 mval dir> [tau]   held-out wells, stroke-free, only the fused keep decisions (per-mode frame, no fills / learned joins / edges)
X=/workspace/scratch/fx; D=/workspace/scratch/dup; cd /workspace/rogii/work
export RF_REP2=0.7 RF_MODE=all RF_TRIM=30 RF_TRIMSIDE=left G1_FIX_PRED=$D/fix26 G1_FIX_TABLE=$D/fix8_b12.parquet ALT_SKIP=$D/wells_b12_8.txt
export G1_PRED=$3 G1_TABLE=$3/fused.parquet G1_COL=f G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$2 G1_ALT_TABLE=$2/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0
S="[{\"tag\":\"$1\",\"repfix\":true,\"kind\":\"infl\",\"rows\":\"sweep\",\"dend\":16,\"xmargin\":16,\"a_mode\":\"aw\",\"a_max\":16,\"auto_K\":true,\"pick\":\"widest\",\"dot_len\":400,\"stroke_nd\":0,\"max_dot\":2000,\"K\":0,\"wgam\":1.0,\"dec\":{\"max_jump\":256.0,\"max_gap\":8,\"tau\":${4:-0.35}}}]"
LOG=$X/f_$1.log bash cpu.sh 9 $X/fastscore.py "$S"; grep -v -i warn $X/f_$1.log | tail -1 | grep -o "^[A-Za-z0-9_]* *mean [0-9.]* rew [0-9.]* | bw[^|]*\|pairs [0-9.]* missed [0-9.]* spurious [0-9.]*" | paste -sd' '
