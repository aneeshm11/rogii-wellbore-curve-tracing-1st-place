#!/usr/bin/env bash
# Round 3 of test-focused self-training (12-13/14): d10w, d12w, d11w, e22w, g31w = 6k steps from the round-2 members on
# pseudo/s50_carve_pm (labels from the round-2 fusion; 1-bit labels from s24; test wells x2). As each member's dumps land: single
# pipeline; d10w also the bundle chain; held-out fusion with round-2 members where round 3 is not done yet. After d12w: early
# per-mode files; after all five: full fusion s60_tf3 and per-mode files (1-bit wells from s24), strokes j256 at K3.5 and K4.2.
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg; B=/workspace/scratch/bundle; G=/workspace/scratch/g1
say() { echo "$(date -u +%H:%M:%S) $*"; }
declare -A PIPE=([d10w]=s60s_d10w [d11w]=s60s_d11w [d12w]=s60s_d12w [g31w]=s60s_g31w [e22w]=s60s_e22w)
declare -A OLD=([d11w]=s50s_d11u [d12w]=s50s_d12u [g31w]=s50s_g31u [e22w]=s50s_e22u)
done_=""
mkmf() {
  local f=$K/mf_$1.txt
  echo "# name|val_dir|val_table|val_col|test_dir|test_table|test_col|weight" > $f
  if [[ " $done_ " == *" d10w "* ]] && [ -e $R/merged/s60s_d10wr53f/test/cands_s2h.parquet ]; then
    echo "d10wr53fh|$R/merged/s60s_d10wr53f/val|cands_s2h.parquet|s2|$R/merged/s60s_d10wr53f/test|cands_s2h.parquet|s2|2" >> $f
  else
    echo "d10ur53fh|$R/merged/s50s_d10ur53f/val|cands_s2h.parquet|s2|$R/merged/s50s_d10ur53f/test|cands_s2h.parquet|s2|2" >> $f
  fi
  for m in d11w d12w g31w e22w; do
    if [[ " $done_ " == *" $m "* ]]; then p=${PIPE[$m]}; else p=${OLD[$m]}; fi
    echo "$p|$R/merged/$p/val|cands_s2.parquet|s2|$R/merged/$p/test|cands_s2.parquet|s2|1" >> $f
  done
}
permode() {  # <fusion name> <tag> <K> <max_jump> <out dir>
  local Z=/workspace/scratch/fs/$1
  local S="{\"tag\":\"$2\",\"kind\":\"infl\",\"rows\":\"sweep\",\"dend\":16,\"xmargin\":16,\"a_mode\":\"aw\",\"a_max\":16,\"auto_K\":true,\"pick\":\"widest\",\"dot_len\":400,\"stroke_nd\":0,\"max_dot\":2000,\"K\":$3,\"wgam\":1.0,\"dec\":{\"max_jump\":$4,\"max_gap\":8}}"
  BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z/mtest/d BT_ALT_TABLE=$Z/mtest/d/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
    LOG=$G/build_$2.log bash cpu.sh 8 $G/build_test.py "$S" /workspace/rogii/subs/$5
  say "file $5: $(grep -v -i warn $G/build_$2.log | grep -E 'md5|differs|Traceback' | tail -1 | cut -c1-200)"
}
REF=$W/logs/fs_s50_d10u_d12u_d11u_e22u_g31u.log
for m in d10w d12w d11w e22w g31w; do
  for t in fvall ftest; do until [ -e $R/$m/pred_$t/DONE ]; do sleep 60; done; done
  p=${PIPE[$m]}
  PN=$p MEMBERS="$m" bash $K/pipe_genN.sh > $W/logs/pipe_$p.log 2>&1
  say "$m single: $(grep -h 'held-out CV' $W/logs/pipe_$p.log | tail -1 | cut -c1-160)"
  if [ "$m" = "d10w" ]; then
    PR=d10wr53f_cst
    TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_d10w_val.log \
      bash cpu.sh 8 $B/rib_dump.py $R/d10w/pred_fvall $B/regions_val_d10.parquet $R/r53_ribc/rib/val_col $R/$PR/pred_fvall $R/r51_rib/rib/val > /dev/null 2>&1
    TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_d10w_test.log \
      bash cpu.sh 8 $B/rib_dump.py $R/d10w/pred_ftest $B/regions_test_d10.parquet $R/r53_ribc/rib/test_col $R/$PR/pred_ftest $R/r51_rib/rib/test > /dev/null 2>&1
    touch $R/$PR/pred_fvall/DONE $R/$PR/pred_ftest/DONE
    PN=s60s_d10wr53f MEMBERS="$PR" bash $K/pipe_genN.sh > $W/logs/pipe_s60s_d10wr53f.log 2>&1
    CUDA_VISIBLE_DEVICES="" /workspace/env/bin/python $B/mk_hybrid.py s60s_d10wr53f $PR s60s_d10w 2>&1 | grep -v -i warn
    say "d10w bundle-treated single: $(grep -h 'held-out CV' $W/logs/pipe_s60s_d10wr53f.log | tail -1 | cut -c1-160)"
  fi
  done_="$done_ $m"
  nm=s60_$(echo $done_ | tr ' ' '_')
  mkmf $nm
  NAME=$nm MF=$K/mf_$nm.txt TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_$nm.log 2>&1
  say "fusion $nm (held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_$nm.log | cut -c1-200)"
  say "   round-2 five:         $(grep -h -E '^\[fused\]' $REF 2>/dev/null | tail -1 | cut -c1-200)"
  if [ "$m" = "d12w" ]; then                                   # early files: d10w + d12w in round 3, the other three round 2
    cp $K/mf_$nm.txt $K/mf_s60_early.txt
    NAME=s60_early MF=$K/mf_s60_early.txt TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s60_early.log 2>&1
    permode s60_early TF3e_j256 3.5 256.0 s60_early_pm_j256
    permode s60_early TF3e_j256K42 4.2 256.0 s60_early_pm_j256_K42
  fi
done
nm=s60_tf3; mkmf $nm
NAME=$nm MF=$K/mf_$nm.txt TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_$nm.log 2>&1
say "full fusion $nm test side done"
permode s60_tf3 TF3_j256 3.5 256.0 s60_tf3_pm_j256
permode s60_tf3 TF3_j256K42 4.2 256.0 s60_tf3_pm_j256_K42
say "TF3 BUILD DONE"
