#!/usr/bin/env bash
# sharded parallel test build (3 x 9 processes):  bash build_sh.sh <out name> '<extra spec fields>' <K>
# frame = production per-mode fusion + gated single-copy override of the 24 repeated-track wells + options of alt_var.py ("alt", "sag", "rk")
set -uo pipefail
cd /workspace/rogii/work; F=/workspace/scratch/fs; D=/workspace/scratch/dup; X=/workspace/scratch/fx; Z=$F/s52a_1_t/mtest/d; OUT=/workspace/rogii/subs/$1; N=${SHARDS:-3}
SPEC="{\"repfix\":true,$2,\"kind\":\"infl\",\"rows\":\"sweep\",\"dend\":16,\"xmargin\":16,\"a_mode\":\"aw\",\"a_max\":16,\"auto_K\":true,\"pick\":\"widest\",\"dot_len\":400,\"stroke_nd\":0,\"max_dot\":2000,\"K\":$3,\"wgam\":${WGAM:-1.0},\"dec\":{\"max_jump\":256.0,\"max_gap\":8}}"
mkdir -p $OUT; rm -f $OUT/part_*
WL=${WLIST:-$D/wells_test_all.txt}; export ALTDIR=$X/alt12_t ALT_SKIP=$WL RF_ONLY=$WL RF_MODE=all RF_TRIM=${RTRIM:-30} RF_TRIMSIDE=left BT_FIX_PRED=${FIXPRED:-$F/s64_fmask/mtest/d} BT_FIX_TABLE=${FIXTABLE:-$D/fix_s52a_1_pm_j256_sc24g.parquet} \
  BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z BT_ALT_TABLE=$Z/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 NPROC=9
for i in $(seq 0 $((N - 1))); do SHARD=$i/$N LOG=$X/build_$1.$i.log bash cpu.sh 9 $X/fastbuild.py "$SPEC" $OUT & done; wait
grep -h -v -i warn $X/build_$1.?.log | grep -E "shard|errors|Traceback|Error|missing" | cut -c1-330; echo "$(date -u +%H:%M:%S) BUILD $1 DONE"
