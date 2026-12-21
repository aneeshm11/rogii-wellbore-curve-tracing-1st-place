#!/usr/bin/env bash
# b12frame.sh <package run name> <tag> [K] [tau json]   held-out wells in the full frame (strokes, fill, joins, split edges) with the tables of a package run
N=$1; T=/workspace/scratch/repro_run/$N/tmp; X=/workspace/scratch/fx; D=/workspace/scratch/dup; cd /workspace/rogii/work
export RF_REP2=0.7 RF_MODE=all RF_TRIM=30 RF_TRIMSIDE=left G1_FIX_PRED=$D/fix26 G1_FIX_TABLE=$D/fix8_b12.parquet ALT_SKIP=$D/wells_b12_8.txt ALTDIR=$T/fx/alt12
F52=$T/fs/${S52:-s52p}/mval/d; F24=$T/fs/${S24:-s24p}/mval/d
export G1_PRED=$F24 G1_TABLE=$F24/fused.parquet G1_COL=f G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$F52 G1_ALT_TABLE=$F52/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0
S="[{\"tag\":\"$2\",\"repfix\":true,\"altl\":{\"dir\":\"$T/fx/alt_acc\",\"pad\":8},\"jl\":{\"dir\":\"$T/fx/join_p\",\"thr\":0.4},\"th\":{\"feat\":\"$T/fx/th_val\",\"p\":\"$T/fx/th_p\",\"K\":6.5,\"top\":0.12},\"rk\":{\"feat\":\"$T/fx/rk_val\",\"p\":[\"$T/fx/rk/o0\",\"$T/fx/rk/o1\",\"$T/fx/rk/o2\"],\"c0\":0.02,\"top\":0.18},\"strip\":{\"dir\":\"$T/fx/split_p\",\"thr\":0.2,\"mode\":\"comb\",\"m\":6,\"lim\":46},\"kind\":\"infl\",\"rows\":\"sweep\",\"dend\":16,\"xmargin\":16,\"a_mode\":\"aw\",\"a_max\":16,\"auto_K\":true,\"pick\":\"widest\",\"dot_len\":400,\"stroke_nd\":0,\"max_dot\":2000,\"K\":${3:-8.5},\"wgam\":0.5,\"dec\":{\"max_jump\":256.0,\"max_gap\":8${4:-}}}]"
LOG=$X/f_$2.log bash cpu.sh 9 $X/fastscore.py "$S"; grep -v -i warn $X/f_$2.log | tail -1 | cut -c1-330
