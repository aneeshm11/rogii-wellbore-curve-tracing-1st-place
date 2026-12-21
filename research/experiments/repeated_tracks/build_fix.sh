#!/usr/bin/env bash
# 12-19: test file = production per-mode build + single-copy override for the wells listed in $1 (one id per line), replicas into
# all copies.  [FIXDIR=<fusion dir of the single-copy run>] bash build_fix.sh <well list> <out name> [RF_TRIM] [RF_TRIMSIDE] [ALT fusion dir (default s52a_1_t)]
set -uo pipefail
W=/workspace/rogii/work; cd $W; X=/workspace/scratch/dup; G=/workspace/scratch/g1
LIST=$1; OUT=/workspace/rogii/subs/$2; F=${FIXDIR:-/workspace/scratch/fs/s64_fmask/mtest/d}; Z=${5:-/workspace/scratch/fs/s52a_1_t/mtest/d}
/workspace/env/bin/python -I -c "
import pandas as pd, sys
ids = set(open('$LIST').read().split()); t = pd.read_parquet('${FIXTABLE:-$F/fusedf.parquet}'); t = t[t.id.isin(ids)]; t.to_parquet('$X/fix_$2.parquet'); print('override table:', t.id.nunique(), 'wells,', len(t), 'candidates')"
SPEC='{"repfix":true,"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0,"dec":{"max_jump":256.0,"max_gap":8}}'
RF_ONLY=$LIST RF_MODE=all RF_TRIM=${3:-0} RF_TRIMSIDE=${4:-both} BT_FIX_PRED=$F BT_FIX_TABLE=$X/fix_$2.parquet BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z BT_ALT_TABLE=$Z/fusedf.parquet BT_ALT_COL=f \
  SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/build_$2.log bash cpu.sh 8 $G/build_test.py "$SPEC" $OUT
grep -v -i warn $X/build_$2.log | grep -E "override|errors|md5" | tail -3 | cut -c1-260
echo "$(date -u +%H:%M:%S) BUILD FIX $2 DONE"
