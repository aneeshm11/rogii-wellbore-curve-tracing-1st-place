#!/usr/bin/env bash
# d10v (= d10t + 6k on pseudo/s40_carve_pm, test wells x4 instead of x2) in place of d10u in the round-2 fusion: single pipeline,
# bundle chain, held-out fusion against the round-2 five-member fusion, test side, per-mode file subs/s50v_pm_j256
# (1-bit wells from s24; strokes K3.5 j256). Held-out reads the test focus weakly (b12 pseudo wells are x1), so the file is built anyway.
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg; B=/workspace/scratch/bundle; G=/workspace/scratch/g1
say() { echo "$(date -u +%H:%M:%S) $*"; }
permode() {  # <fusion name> <tag> <K> <max_jump> <out dir>
  local Z=/workspace/scratch/fs/$1
  local S="{\"tag\":\"$2\",\"kind\":\"infl\",\"rows\":\"sweep\",\"dend\":16,\"xmargin\":16,\"a_mode\":\"aw\",\"a_max\":16,\"auto_K\":true,\"pick\":\"widest\",\"dot_len\":400,\"stroke_nd\":0,\"max_dot\":2000,\"K\":$3,\"wgam\":1.0,\"dec\":{\"max_jump\":$4,\"max_gap\":8}}"
  BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z/mtest/d BT_ALT_TABLE=$Z/mtest/d/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
    LOG=$G/build_$2.log bash cpu.sh 8 $G/build_test.py "$S" /workspace/rogii/subs/$5
  say "file $5: $(grep -v -i warn $G/build_$2.log | grep -E 'md5|differs|Traceback' | tail -1 | cut -c1-200)"
}
for t in fvall ftest; do until [ -e $R/d10v/pred_$t/DONE ]; do sleep 60; done; done
PN=s50s_d10v MEMBERS="d10v" bash $K/pipe_genN.sh > $W/logs/pipe_s50s_d10v.log 2>&1
say "d10v single: $(grep -h 'held-out CV' $W/logs/pipe_s50s_d10v.log | tail -1 | cut -c1-160)"
PR=d10vr53f_cst
TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_d10v_val.log \
  bash cpu.sh 8 $B/rib_dump.py $R/d10v/pred_fvall $B/regions_val_d10.parquet $R/r53_ribc/rib/val_col $R/$PR/pred_fvall $R/r51_rib/rib/val > /dev/null 2>&1
TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_d10v_test.log \
  bash cpu.sh 8 $B/rib_dump.py $R/d10v/pred_ftest $B/regions_test_d10.parquet $R/r53_ribc/rib/test_col $R/$PR/pred_ftest $R/r51_rib/rib/test > /dev/null 2>&1
touch $R/$PR/pred_fvall/DONE $R/$PR/pred_ftest/DONE
PN=s50s_d10vr53f MEMBERS="$PR" bash $K/pipe_genN.sh > $W/logs/pipe_s50s_d10vr53f.log 2>&1
CUDA_VISIBLE_DEVICES="" /workspace/env/bin/python $B/mk_hybrid.py s50s_d10vr53f $PR s50s_d10v 2>&1 | grep -v -i warn
say "d10v bundle-treated single: $(grep -h 'held-out CV' $W/logs/pipe_s50s_d10vr53f.log | tail -1 | cut -c1-160)"
say "   d10u bundle-treated:      $(grep -h 'held-out CV' $W/logs/pipe_s50s_d10ur53f.log 2>/dev/null | tail -1 | cut -c1-160)"
until grep -q "^\[fused\]" $W/logs/fs_s50_d10u_d12u_d11u_e22u_g31u.log 2>/dev/null; do sleep 60; done   # round-2 members all merged
f=$K/mf_s50v.txt
{ echo "# name|val_dir|val_table|val_col|test_dir|test_table|test_col|weight"
  echo "d10vr53fh|$R/merged/s50s_d10vr53f/val|cands_s2h.parquet|s2|$R/merged/s50s_d10vr53f/test|cands_s2h.parquet|s2|2"
  for p in s50s_d11u s50s_d12u s50s_g31u s50s_e22u; do echo "$p|$R/merged/$p/val|cands_s2.parquet|s2|$R/merged/$p/test|cands_s2.parquet|s2|1"; done; } > $f
NAME=s50v MF=$f TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s50v.log 2>&1
say "fusion s50v (held-out):    $(grep -h -E '^\[fused\]' $W/logs/fs_s50v.log | cut -c1-200)"
say "   round-2 five (d10u):    $(grep -h -E '^\[fused\]' $W/logs/fs_s50_d10u_d12u_d11u_e22u_g31u.log | tail -1 | cut -c1-200)"
NAME=s50v_t MF=$f TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s50v_t.log 2>&1
permode s50v_t TF2v_j256 3.5 256.0 s50v_pm_j256
say "D10V EVAL DONE"
