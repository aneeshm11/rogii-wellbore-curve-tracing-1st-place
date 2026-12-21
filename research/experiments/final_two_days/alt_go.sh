#!/usr/bin/env bash
# bash alt_go.sh <tag> '<alt json>' [K]   -> one variant on 8 cores; result line in fx/alt_<tag>.log
Z=/workspace/scratch/fs/s52a_1/mval/d; cd /workspace/rogii/work
S="\"kind\":\"infl\",\"rows\":\"sweep\",\"dend\":16,\"xmargin\":16,\"a_mode\":\"aw\",\"a_max\":16,\"auto_K\":true,\"pick\":\"widest\",\"dot_len\":400,\"stroke_nd\":0,\"max_dot\":2000,\"K\":${3:-3.5},\"wgam\":1.0,\"dec\":{\"max_jump\":256.0,\"max_gap\":8}"
G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=/workspace/scratch/fx/alt_$1.log \
  timeout 560 bash cpu.sh 8 /workspace/scratch/fx/alt_var.py "[{\"tag\":\"$1\",\"alt\":$2,$S}]"
grep -v -i warn /workspace/scratch/fx/alt_$1.log | tail -1 | cut -c1-330
