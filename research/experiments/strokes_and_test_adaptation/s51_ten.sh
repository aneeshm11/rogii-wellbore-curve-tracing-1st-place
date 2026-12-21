#!/usr/bin/env bash
# 10-member test-focused fusion (12-13/14): the five round-1 members (d10tr53fh, d11h, d12t, g31t, e22t) together with the five
# round-2 members (d10ur53fh, d11u, d12u, g31u, e22u). Question for the GPU plan of the last days: do MORE test-adapted members add on
# the test side (3 -> 5 members gave +0.0005 on the board), or only more rounds? Held-out first (b12 reads the test focus weakly),
# then the test side and a per-mode file at s50a's settings (1-bit from s24, K3.5 j256) for a clean board comparison with s50a.
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg; G=/workspace/scratch/g1
say() { echo "$(date -u +%H:%M:%S) $*"; }
permode() {  # <fusion name> <tag> <K> <max_jump> <out dir>
  local Z=/workspace/scratch/fs/$1
  local S="{\"tag\":\"$2\",\"kind\":\"infl\",\"rows\":\"sweep\",\"dend\":16,\"xmargin\":16,\"a_mode\":\"aw\",\"a_max\":16,\"auto_K\":true,\"pick\":\"widest\",\"dot_len\":400,\"stroke_nd\":0,\"max_dot\":2000,\"K\":$3,\"wgam\":1.0,\"dec\":{\"max_jump\":$4,\"max_gap\":8}}"
  BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z/mtest/d BT_ALT_TABLE=$Z/mtest/d/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
    LOG=$G/build_$2.log bash cpu.sh 8 $G/build_test.py "$S" /workspace/rogii/subs/$5
  say "file $5: $(grep -v -i warn $G/build_$2.log | grep -E 'md5|differs|Traceback' | tail -1 | cut -c1-200)"
}
REF=$W/logs/fs_s50_d10u_d12u_d11u_e22u_g31u.log
until grep -q "^\[fused\]" $REF 2>/dev/null; do sleep 60; done          # all five round-2 members merged
f=$K/mf_s51_ten.txt
{ echo "# name|val_dir|val_table|val_col|test_dir|test_table|test_col|weight"
  echo "d10ur53fh|$R/merged/s50s_d10ur53f/val|cands_s2h.parquet|s2|$R/merged/s50s_d10ur53f/test|cands_s2h.parquet|s2|2"
  for p in s50s_d11u s50s_d12u s50s_g31u s50s_e22u; do echo "$p|$R/merged/$p/val|cands_s2.parquet|s2|$R/merged/$p/test|cands_s2.parquet|s2|1"; done
  echo "d10tr53fh|$R/merged/s28s_d10tr53f/val|cands_s2h.parquet|s2|$R/merged/s28s_d10tr53f/test|cands_s2h.parquet|s2|2"
  for p in s27s_d11h s28s_d12t s28s_g31t s28s_e22t; do echo "$p|$R/merged/$p/val|cands_s2.parquet|s2|$R/merged/$p/test|cands_s2.parquet|s2|1"; done; } > $f
NAME=s51_ten MF=$f TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s51_ten.log 2>&1
say "fusion s51_ten (held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_s51_ten.log | cut -c1-200)"
say "   round-2 five:           $(grep -h -E '^\[fused\]' $REF | tail -1 | cut -c1-200)"
say "   round-1 five:           $(grep -h -E '^\[fused\]' $W/logs/fs_s40_tfocus.log | tail -1 | cut -c1-200)"
NAME=s51_ten_t MF=$f TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s51_ten_t.log 2>&1
permode s51_ten_t TEN_j256 3.5 256.0 s51_ten_pm_j256
say "S51 TEN DONE"
