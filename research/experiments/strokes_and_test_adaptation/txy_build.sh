#!/usr/bin/env bash
# Combined test-adapted fusion (12-14): round-1 five (t) + x chain (replicates, round-1 labels) + y chain (one round, round-1-fusion
# labels) = 15 members, 3 per family; the default weights (d10 family 2, others 1) keep every family's share (d10 33 %).
# Waits until both chains are merged; held-out, test side, per-mode files (1-bit from s24, j256) at K3.5 and K4.2.
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg; G=/workspace/scratch/g1
say() { echo "$(date -u +%H:%M:%S) $*"; }
geo() { echo "$1|$R/merged/$2/val|cands_s2h.parquet|s2|$R/merged/$2/test|cands_s2h.parquet|s2|2"; }
mem() { echo "$1|$R/merged/$1/val|cands_s2.parquet|s2|$R/merged/$1/test|cands_s2.parquet|s2|1"; }
permode() {  # <fusion name> <tag> <K> <max_jump> <out dir>
  local Z=/workspace/scratch/fs/$1
  local S="{\"tag\":\"$2\",\"kind\":\"infl\",\"rows\":\"sweep\",\"dend\":16,\"xmargin\":16,\"a_mode\":\"aw\",\"a_max\":16,\"auto_K\":true,\"pick\":\"widest\",\"dot_len\":400,\"stroke_nd\":0,\"max_dot\":2000,\"K\":$3,\"wgam\":1.0,\"dec\":{\"max_jump\":$4,\"max_gap\":8}}"
  BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z/mtest/d BT_ALT_TABLE=$Z/mtest/d/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
    LOG=$G/build_$2.log bash cpu.sh 8 $G/build_test.py "$S" /workspace/rogii/subs/$5
  say "file $5: $(grep -v -i warn $G/build_$2.log | grep -E 'md5|differs|Traceback' | tail -1 | cut -c1-200)"
}
until grep -q "X BUILD DONE" $G/x_build.out 2>/dev/null && grep -q "Y BUILD DONE" $G/y_build.out 2>/dev/null; do sleep 120; done
f=$K/mf_s55_txy.txt
{ echo "# name|val_dir|val_table|val_col|test_dir|test_table|test_col|weight"
  geo d10tr53fh s28s_d10tr53f; for p in s27s_d11h s28s_d12t s28s_g31t s28s_e22t; do mem $p; done
  geo d10xr53fh s52s_d10xr53f; for p in s52s_d11x s52s_d12x s52s_g31x s52s_e22x; do mem $p; done
  geo d10yr53fh s53s_d10yr53f; for p in s53s_d11y s53s_d12y s53s_g31y s53s_e22y; do mem $p; done; } > $f
NAME=s55_txy MF=$f TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s55_txy.log 2>&1
say "fusion s55_txy (15 members, held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_s55_txy.log | cut -c1-200)"
say "   round-1 five s40_tfocus:           $(grep -h -E '^\[fused\]' $W/logs/fs_s40_tfocus.log | tail -1 | cut -c1-200)"
NAME=s55_txy_t MF=$f TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s55_txy_t.log 2>&1
permode s55_txy_t TXY_j256 3.5 256.0 s55_txy_pm_j256
permode s55_txy_t TXY_j256K42 4.2 256.0 s55_txy_pm_j256_K42
say "TXY BUILD DONE"
