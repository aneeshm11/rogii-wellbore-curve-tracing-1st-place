#!/usr/bin/env bash
# 12-19: rebuild the production test file with the current (patched) builders, all opt-in switches off, and compare md5 with the
# 12-13 build (98614e1c488c7667f321d6a44080a2bd).
set -uo pipefail
cd /workspace/rogii/work; Z=/workspace/scratch/fs/s52a_1_t/mtest/d; OUT=/workspace/rogii/subs/verify_prod_1219b
SPEC='{"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0,"dec":{"max_jump":256.0,"max_gap":8}}'
BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z BT_ALT_TABLE=$Z/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
  LOG=/workspace/scratch/gpu2/verify_prod.log bash cpu.sh 8 /workspace/scratch/g1/build_test.py "$SPEC" $OUT
grep -v -i warn /workspace/scratch/gpu2/verify_prod.log | tail -4 | cut -c1-260
ls -la $OUT | cut -c1-120
for f in $OUT/submission.csv $OUT/submission.csv.zip; do [ -f $f ] && echo "$(md5sum $f | cut -c1-32) $f"; done
echo "$(date -u +%H:%M:%S) VERIFY PROD DONE"
