#!/usr/bin/env bash
# test-side sidecar of alternative paths (12 sources), flagged repeated-track wells excluded
set -uo pipefail
cd /workspace/rogii/work; F=/workspace/scratch/fs; X=/workspace/scratch/fx; D=/workspace/scratch/dup; Z=$F/s52a_1_t/mtest/d
[ -e $F/i02_t/DONE ] || { MIN_PROB=0 SUB_NDIGITS=1 FAM_SET=all LOG=$X/resc_i02.log bash cpu.sh 8 tools/rescore_dump.py runs/merged/s60s_i02/test runs/merged/s60s_i02/test/cands_s2.parquet s2 $F/i02_t 0.02 && touch $F/i02_t/DONE; }
echo "$(date -u +%H:%M:%S) i02 rescored: $(ls $F/i02_t/*.npz | wc -l) wells"
SRC="[[\"d10tr\",\"$F/s52a_1_t/test_0\"],[\"d10xr\",\"$F/s52a_1_t/test_1\"],[\"d11h\",\"$F/s52a_1_t/test_2\"],[\"d12t\",\"$F/s52a_1_t/test_3\"],[\"g31t\",\"$F/s52a_1_t/test_4\"],[\"e22t\",\"$F/s52a_1_t/test_5\"],[\"i02\",\"$F/i02_t\"],[\"d10r\",\"$F/s24_fuse5g/test_0\"],[\"d11\",\"$F/s24_fuse5g/test_1\"],[\"d12\",\"$F/s24_fuse5g/test_2\"],[\"g31\",\"$F/s24_fuse5g/test_3\"],[\"e22\",\"$F/s24_fuse5g/test_4\"]]"
ALT_TEST=1 ALT_SKIP=$D/wells_test_all.txt BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z BT_ALT_TABLE=$Z/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/alt_side_t.log \
  bash cpu.sh 8 $X/alt_side.py $X/alt12_t "$SRC"
grep -v -i warn $X/alt_side_t.log | tail -3 | cut -c1-400; echo "$(date -u +%H:%M:%S) ALT TEST SIDE DONE: $(ls $X/alt12_t/*.npz | wc -l) wells"
