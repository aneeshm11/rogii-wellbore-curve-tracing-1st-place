#!/usr/bin/env bash
# bash build_cb.sh <out name> '<extra spec fields>' [K]   test file: production per-mode frame + options + gated single-copy override of the 24 flagged wells
set -uo pipefail
cd /workspace/rogii/work; F=/workspace/scratch/fs; D=/workspace/scratch/dup; X=/workspace/scratch/fx; Z=$F/s52a_1_t/mtest/d; OUT=/workspace/rogii/subs/$1
SPEC="{\"repfix\":true,$2,\"kind\":\"infl\",\"rows\":\"sweep\",\"dend\":16,\"xmargin\":16,\"a_mode\":\"aw\",\"a_max\":${AMAX:-16},\"auto_K\":true,\"pick\":\"widest\",\"dot_len\":400,\"stroke_nd\":0,\"max_dot\":2000,\"K\":${3:-3.5},\"wgam\":1.0,\"dec\":{\"max_jump\":256.0,\"max_gap\":8}}"
ALTDIR=$X/alt12_t ALT_SKIP=$D/wells_test_all.txt RF_ONLY=$D/wells_test_all.txt RF_MODE=all RF_TRIM=30 RF_TRIMSIDE=left \
  BT_FIX_PRED=$F/s64_fmask/mtest/d BT_FIX_TABLE=$D/fix_s52a_1_pm_j256_sc24g.parquet BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z BT_ALT_TABLE=$Z/fusedf.parquet BT_ALT_COL=f \
  SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/build_$1.log bash cpu.sh ${CORES:-8} ${BUILDER:-$X/build_alt.py} "$SPEC" $OUT
grep -v -i warn $X/build_$1.log | grep -E "override|errors|md5|Traceback|Error|identical" | tail -4 | cut -c1-300
echo "$(date -u +%H:%M:%S) BUILD $1 DONE"
