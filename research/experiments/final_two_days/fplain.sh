#!/usr/bin/env bash
# bash fplain.sh <tag> '<dec json>' '<extra fields or "x":0>'   stroke-free frame, fast scorer, summary against the old stroke-free file (max_jump 64)
Z=/workspace/scratch/fs/s52a_1/mval/d; cd /workspace/rogii/work; rm -f /workspace/scratch/fx/f_$1.log
G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=/workspace/scratch/fx/f_$1.log timeout 300 bash cpu.sh 9 /workspace/scratch/fx/fastscore.py "[{\"tag\":\"$1\",\"kind\":\"base\",\"dec\":$2,$3}]"
grep -v -i warn /workspace/scratch/fx/f_$1.log | tail -1 | cut -c1-110
