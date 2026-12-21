#!/usr/bin/env bash
# 20-member ensemble (s62_txmn) at K5: waits for big_build's test-side fusion, then one per-mode build at K5.0.
set -uo pipefail
W=/workspace/rogii/work; cd $W; G=/workspace/scratch/g1; Z=/workspace/scratch/fs/s62_txmn_t
until grep -q "file s62_txmn_pm_j256_K42" $G/big_s62.out 2>/dev/null; do sleep 120; done
S='{"tag":"s62_txmn_K50","kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":5.0,"wgam":1.0,"dec":{"max_jump":256.0,"max_gap":8}}'
BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z/mtest/d BT_ALT_TABLE=$Z/mtest/d/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
  LOG=$G/build_s62_txmn_K50.log bash cpu.sh 8 $G/build_test.py "$S" /workspace/rogii/subs/s62_txmn_pm_j256_K50
echo "$(date -u +%H:%M:%S) file s62_txmn_pm_j256_K50: $(grep -v -i warn $G/build_s62_txmn_K50.log | grep -E 'md5|Traceback' | tail -1 | cut -c1-180)"
