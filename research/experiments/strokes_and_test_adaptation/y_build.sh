#!/usr/bin/env bash
# y chain (12-13): ONE round of the round-1 recipe from *_cst on pseudo/s40_carve_pm (labels of the round-1 fusion; 1-bit from s24):
# d10y, d12y, e22y, g31y test x2, d11y without boost (d11h's recipe), 8k steps, lr 1e-4, seeds 120-124. Question: does one round on
# the better teacher beat the round-1 labels (d10u's drop was the second round's drift: its labels are as good as s24's on b12)?
# Same structure as x_build.sh: singles, d10y bundle chain, held-out swap (y for its round-1 twin) and add (round-1 five + landed y)
# fusions, per-mode files (1-bit from s24, j256) after 1 / 3 / 5 y members (K3.5; 10-member also K4.2) and the y-only five.
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg; B=/workspace/scratch/bundle; G=/workspace/scratch/g1
say() { echo "$(date -u +%H:%M:%S) $*"; }
HDR="# name|val_dir|val_table|val_col|test_dir|test_table|test_col|weight"
geo() { echo "$1|$R/merged/$2/val|cands_s2h.parquet|s2|$R/merged/$2/test|cands_s2h.parquet|s2|${3:-2}"; }     # <name> <merged dir> [weight]
mem() { echo "$1|$R/merged/$1/val|cands_s2.parquet|s2|$R/merged/$1/test|cands_s2.parquet|s2|${2:-1}"; }
declare -A XP=([d10y]=s53s_d10yr53f [d11y]=s53s_d11y [d12y]=s53s_d12y [g31y]=s53s_g31y [e22y]=s53s_e22y)
declare -A TP=([d10y]=s28s_d10tr53f [d11y]=s27s_d11h [d12y]=s28s_d12t [g31y]=s28s_g31t [e22y]=s28s_e22t)
line() {  # <member> <x|t> [weight]
  local m=$1 p; if [ "$2" = x ]; then p=${XP[$m]}; else p=${TP[$m]}; fi
  if [ "$m" = d10y ]; then if [ "$2" = x ]; then geo d10yr53fh $p ${3:-2}; else geo d10tr53fh $p ${3:-2}; fi; else mem $p ${3:-1}; fi
}
permode() {  # <fusion name> <tag> <K> <max_jump> <out dir>
  local Z=/workspace/scratch/fs/$1
  local S="{\"tag\":\"$2\",\"kind\":\"infl\",\"rows\":\"sweep\",\"dend\":16,\"xmargin\":16,\"a_mode\":\"aw\",\"a_max\":16,\"auto_K\":true,\"pick\":\"widest\",\"dot_len\":400,\"stroke_nd\":0,\"max_dot\":2000,\"K\":$3,\"wgam\":1.0,\"dec\":{\"max_jump\":$4,\"max_gap\":8}}"
  BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z/mtest/d BT_ALT_TABLE=$Z/mtest/d/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
    LOG=$G/build_$2.log bash cpu.sh 8 $G/build_test.py "$S" /workspace/rogii/subs/$5
  say "file $5: $(grep -v -i warn $G/build_$2.log | grep -E 'md5|differs|Traceback' | tail -1 | cut -c1-200)"
}
REF1=$W/logs/fs_s40_tfocus.log
ALL="d10y d12y d11y e22y g31y"; done_=""; n=0
for m in $ALL; do
  for t in fvall ftest; do until [ -e $R/$m/pred_$t/DONE ]; do sleep 60; done; done
  PN=s53s_$m MEMBERS="$m" bash $K/pipe_genN.sh > $W/logs/pipe_s53s_$m.log 2>&1
  say "$m single: $(grep -h 'held-out CV' $W/logs/pipe_s53s_$m.log | tail -1 | cut -c1-160)"
  if [ "$m" = "d10y" ]; then
    PR=d10yr53f_cst
    TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_d10y_val.log \
      bash cpu.sh 8 $B/rib_dump.py $R/d10y/pred_fvall $B/regions_val_d10.parquet $R/r53_ribc/rib/val_col $R/$PR/pred_fvall $R/r51_rib/rib/val > /dev/null 2>&1
    TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_d10y_test.log \
      bash cpu.sh 8 $B/rib_dump.py $R/d10y/pred_ftest $B/regions_test_d10.parquet $R/r53_ribc/rib/test_col $R/$PR/pred_ftest $R/r51_rib/rib/test > /dev/null 2>&1
    touch $R/$PR/pred_fvall/DONE $R/$PR/pred_ftest/DONE
    PN=s53s_d10yr53f MEMBERS="$PR" bash $K/pipe_genN.sh > $W/logs/pipe_s53s_d10yr53f.log 2>&1
    CUDA_VISIBLE_DEVICES="" /workspace/env/bin/python $B/mk_hybrid.py s53s_d10yr53f $PR s53s_d10y 2>&1 | grep -v -i warn
    say "d10y bundle-treated single: $(grep -h 'held-out CV' $W/logs/pipe_s53s_d10yr53f.log | tail -1 | cut -c1-160)"
    say "   d10t bundle-treated:      $(grep -h 'held-out CV' $W/logs/pipe_s28s_d10tr53f.log 2>/dev/null | tail -1 | cut -c1-160)"
  fi
  done_="$done_ $m"; n=$((n+1))
  # swap: round-1 five with the landed x members in place of their twins
  f=$K/mf_s53w_$n.txt; echo "$HDR" > $f
  for q in d10y d11y d12y g31y e22y; do if [[ " $done_ " == *" $q "* ]]; then line $q x >> $f; else line $q t >> $f; fi; done
  NAME=s53w_$n MF=$f TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s53w_$n.log 2>&1
  say "swap s53w_$n ($done_ for their twins, held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_s53w_$n.log | cut -c1-200)"
  # add: round-1 five + landed x members
  f=$K/mf_s53a_$n.txt; echo "$HDR" > $f
  for q in d10y d11y d12y g31y e22y; do              # family shares kept: weight = family weight x 2 / members present
    b=1; [ "$q" = d10y ] && b=2; k=1; [[ " $done_ " == *" $q "* ]] && k=2; wq=$(( b * 2 / k ))
    line $q t $wq >> $f; [ $k -eq 2 ] && line $q x $wq >> $f
  done
  NAME=s53a_$n MF=$f TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s53a_$n.log 2>&1
  say "add s53a_$n (round-1 five +$done_, held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_s53a_$n.log | cut -c1-200)"
  say "   round-1 five s40_tfocus:              $(grep -h -E '^\[fused\]' $REF1 | tail -1 | cut -c1-200)"
  if [ $n -eq 1 ] || [ $n -eq 3 ] || [ $n -eq 5 ]; then
    NAME=s53a_${n}_t MF=$f TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s53a_${n}_t.log 2>&1
    permode s53a_${n}_t YADD${n}_j256 3.5 256.0 s53a_${n}_pm_j256
    [ $n -eq 5 ] && permode s53a_${n}_t YADD${n}_j256K42 4.2 256.0 s53a_${n}_pm_j256_K42
  fi
done
f=$K/mf_s53_y5.txt; echo "$HDR" > $f; for q in d10y d11y d12y g31y e22y; do line $q x >> $f; done
NAME=s53_y5 MF=$f TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s53_y5.log 2>&1
say "y-only five s53_y5 (held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_s53_y5.log | cut -c1-200)"
NAME=s53_y5_t MF=$f TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s53_y5_t.log 2>&1
permode s53_y5_t Y5_j256 3.5 256.0 s53_y5_pm_j256
say "Y BUILD DONE"
