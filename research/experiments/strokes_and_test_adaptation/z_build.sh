#!/usr/bin/env bash
# z chain (12-13): one round of the round-1 recipe from *_cst on pseudo/s40_carve_pmu = the y chain's labels (round-1 fusion) with
# adaptation TARGETED at unfamiliar test wells (template with < 20 training wells: 295 of 992; they hold half of the test loss):
# boost ptest_u x4, ptest x1.2 (same total test weight as round 1's uniform x2). z vs y = targeting, chain against chain.
# Same structure as y_build.sh (s54 prefix): singles, d10z bundle chain, swap / add fusions, files after 1 / 3 / 5 members, z-only five.
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg; B=/workspace/scratch/bundle; G=/workspace/scratch/g1
say() { echo "$(date -u +%H:%M:%S) $*"; }
HDR="# name|val_dir|val_table|val_col|test_dir|test_table|test_col|weight"
geo() { echo "$1|$R/merged/$2/val|cands_s2h.parquet|s2|$R/merged/$2/test|cands_s2h.parquet|s2|${3:-2}"; }     # <name> <merged dir> [weight]
mem() { echo "$1|$R/merged/$1/val|cands_s2.parquet|s2|$R/merged/$1/test|cands_s2.parquet|s2|${2:-1}"; }
declare -A XP=([d10z]=s54s_d10zr53f [d11z]=s54s_d11z [d12z]=s54s_d12z [g31z]=s54s_g31z [e22z]=s54s_e22z)
declare -A TP=([d10z]=s28s_d10tr53f [d11z]=s27s_d11h [d12z]=s28s_d12t [g31z]=s28s_g31t [e22z]=s28s_e22t)
line() {  # <member> <x|t> [weight]
  local m=$1 p; if [ "$2" = x ]; then p=${XP[$m]}; else p=${TP[$m]}; fi
  if [ "$m" = d10z ]; then if [ "$2" = x ]; then geo d10zr53fh $p ${3:-2}; else geo d10tr53fh $p ${3:-2}; fi; else mem $p ${3:-1}; fi
}
permode() {  # <fusion name> <tag> <K> <max_jump> <out dir>
  local Z=/workspace/scratch/fs/$1
  local S="{\"tag\":\"$2\",\"kind\":\"infl\",\"rows\":\"sweep\",\"dend\":16,\"xmargin\":16,\"a_mode\":\"aw\",\"a_max\":16,\"auto_K\":true,\"pick\":\"widest\",\"dot_len\":400,\"stroke_nd\":0,\"max_dot\":2000,\"K\":$3,\"wgam\":1.0,\"dec\":{\"max_jump\":$4,\"max_gap\":8}}"
  BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z/mtest/d BT_ALT_TABLE=$Z/mtest/d/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
    LOG=$G/build_$2.log bash cpu.sh 8 $G/build_test.py "$S" /workspace/rogii/subs/$5
  say "file $5: $(grep -v -i warn $G/build_$2.log | grep -E 'md5|differs|Traceback' | tail -1 | cut -c1-200)"
}
REF1=$W/logs/fs_s40_tfocus.log
ALL="d10z d12z d11z e22z g31z"; done_=""; n=0
for m in $ALL; do
  for t in fvall ftest; do until [ -e $R/$m/pred_$t/DONE ]; do sleep 60; done; done
  PN=s54s_$m MEMBERS="$m" bash $K/pipe_genN.sh > $W/logs/pipe_s54s_$m.log 2>&1
  say "$m single: $(grep -h 'held-out CV' $W/logs/pipe_s54s_$m.log | tail -1 | cut -c1-160)"
  if [ "$m" = "d10z" ]; then
    PR=d10zr53f_cst
    TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_d10z_val.log \
      bash cpu.sh 8 $B/rib_dump.py $R/d10z/pred_fvall $B/regions_val_d10.parquet $R/r53_ribc/rib/val_col $R/$PR/pred_fvall $R/r51_rib/rib/val > /dev/null 2>&1
    TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_d10z_test.log \
      bash cpu.sh 8 $B/rib_dump.py $R/d10z/pred_ftest $B/regions_test_d10.parquet $R/r53_ribc/rib/test_col $R/$PR/pred_ftest $R/r51_rib/rib/test > /dev/null 2>&1
    touch $R/$PR/pred_fvall/DONE $R/$PR/pred_ftest/DONE
    PN=s54s_d10zr53f MEMBERS="$PR" bash $K/pipe_genN.sh > $W/logs/pipe_s54s_d10zr53f.log 2>&1
    CUDA_VISIBLE_DEVICES="" /workspace/env/bin/python $B/mk_hybrid.py s54s_d10zr53f $PR s54s_d10z 2>&1 | grep -v -i warn
    say "d10z bundle-treated single: $(grep -h 'held-out CV' $W/logs/pipe_s54s_d10zr53f.log | tail -1 | cut -c1-160)"
    say "   d10t bundle-treated:      $(grep -h 'held-out CV' $W/logs/pipe_s28s_d10tr53f.log 2>/dev/null | tail -1 | cut -c1-160)"
  fi
  done_="$done_ $m"; n=$((n+1))
  # swap: round-1 five with the landed x members in place of their twins
  f=$K/mf_s54w_$n.txt; echo "$HDR" > $f
  for q in d10z d11z d12z g31z e22z; do if [[ " $done_ " == *" $q "* ]]; then line $q x >> $f; else line $q t >> $f; fi; done
  NAME=s54w_$n MF=$f TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s54w_$n.log 2>&1
  say "swap s54w_$n ($done_ for their twins, held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_s54w_$n.log | cut -c1-200)"
  # add: round-1 five + landed x members
  f=$K/mf_s54a_$n.txt; echo "$HDR" > $f
  for q in d10z d11z d12z g31z e22z; do              # family shares kept: weight = family weight x 2 / members present
    b=1; [ "$q" = d10z ] && b=2; k=1; [[ " $done_ " == *" $q "* ]] && k=2; wq=$(( b * 2 / k ))
    line $q t $wq >> $f; [ $k -eq 2 ] && line $q x $wq >> $f
  done
  NAME=s54a_$n MF=$f TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s54a_$n.log 2>&1
  say "add s54a_$n (round-1 five +$done_, held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_s54a_$n.log | cut -c1-200)"
  say "   round-1 five s40_tfocus:              $(grep -h -E '^\[fused\]' $REF1 | tail -1 | cut -c1-200)"
  if [ $n -eq 1 ] || [ $n -eq 3 ] || [ $n -eq 5 ]; then
    NAME=s54a_${n}_t MF=$f TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s54a_${n}_t.log 2>&1
    permode s54a_${n}_t ZADD${n}_j256 3.5 256.0 s54a_${n}_pm_j256
    [ $n -eq 5 ] && permode s54a_${n}_t ZADD${n}_j256K42 4.2 256.0 s54a_${n}_pm_j256_K42
  fi
done
f=$K/mf_s54_z5.txt; echo "$HDR" > $f; for q in d10z d11z d12z g31z e22z; do line $q x >> $f; done
NAME=s54_z5 MF=$f TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s54_z5.log 2>&1
say "z-only five s54_z5 (held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_s54_z5.log | cut -c1-200)"
NAME=s54_z5_t MF=$f TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s54_z5_t.log 2>&1
permode s54_z5_t Z5_j256 3.5 256.0 s54_z5_pm_j256
say "Z BUILD DONE"
