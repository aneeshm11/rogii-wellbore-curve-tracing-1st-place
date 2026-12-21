#!/usr/bin/env bash
# 12-19 forensics: held-out (b12) side of the current best per-mode configuration (1-bit from s24, other modes from s52a_1).
set -uo pipefail
W=/workspace/rogii/work; cd $W; K=/workspace/scratch/pkg; G=/workspace/scratch/g1; X=/workspace/scratch/fx
say() { echo "$(date -u +%H:%M:%S) $*"; }
NAME=s52a_1 MF=$K/mf_s52a_1.txt TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $X/fz_s52a_1.log 2>&1
say "fusion val: $(grep -h -E '^\[fused\]' $W/logs/fs_s52a_1.log | cut -c1-200)"
Z=/workspace/scratch/fs/s52a_1/mval/d
FUSE_WRITE=1 SUB_NDIGITS=1 FAM_SET=all LOG=$X/fuse_write_s52a_1.log bash cpu.sh 8 tools/fuse_eval.py $Z '{"fused":[2,2,2,2,2,2]}'
say "fused table: $(tail -1 $X/fuse_write_s52a_1.log | cut -c1-160)"
S35='{"tag":"PM_K35","kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0,"dec":{"max_jump":256.0,"max_gap":8}}'
G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
  LOG=$X/var_pm.log bash cpu.sh 8 $G/variants_g1.py "[{\"tag\":\"PM_base\",\"kind\":\"base\"}, $S35]"
grep -v -i warn $X/var_pm.log | tail -3 | cut -c1-330
say "PREP DONE"
