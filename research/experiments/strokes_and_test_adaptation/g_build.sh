#!/usr/bin/env bash
# g chain (12-14): round-1 recipe at HALF the dose - 4k steps (round 1: 8k) from *_cst on pseudo/s24_carve_t (test x2; d11g on
# s24_carve without boost, d11h's recipe), seeds 140-144. Dose curve on the board: 8k (round 1) helped, 14k cumulative (round 2) cost
# -0.0017 for one member -> is the optimum below 8k? Same structure as x_build.sh (s56 prefix), files after 1 / 3 / 5 members and g-only five.
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg; B=/workspace/scratch/bundle; G=/workspace/scratch/g1
say() { echo "$(date -u +%H:%M:%S) $*"; }
HDR="# name|val_dir|val_table|val_col|test_dir|test_table|test_col|weight"
geo() { echo "$1|$R/merged/$2/val|cands_s2h.parquet|s2|$R/merged/$2/test|cands_s2h.parquet|s2|${3:-2}"; }     # <name> <merged dir> [weight]
mem() { echo "$1|$R/merged/$1/val|cands_s2.parquet|s2|$R/merged/$1/test|cands_s2.parquet|s2|${2:-1}"; }
declare -A XP=([d10g]=s56s_d10gr53f [d11g]=s56s_d11g [d12g]=s56s_d12g [g31g]=s56s_g31g [e22g]=s56s_e22g)
declare -A TP=([d10g]=s28s_d10tr53f [d11g]=s27s_d11h [d12g]=s28s_d12t [g31g]=s28s_g31t [e22g]=s28s_e22t)
line() {  # <member> <x|t> [weight]
  local m=$1 p; if [ "$2" = x ]; then p=${XP[$m]}; else p=${TP[$m]}; fi
  if [ "$m" = d10g ]; then if [ "$2" = x ]; then geo d10gr53fh $p ${3:-2}; else geo d10tr53fh $p ${3:-2}; fi; else mem $p ${3:-1}; fi
}
permode() {  # <fusion name> <tag> <K> <max_jump> <out dir>
  local Z=/workspace/scratch/fs/$1
  local S="{\"tag\":\"$2\",\"kind\":\"infl\",\"rows\":\"sweep\",\"dend\":16,\"xmargin\":16,\"a_mode\":\"aw\",\"a_max\":16,\"auto_K\":true,\"pick\":\"widest\",\"dot_len\":400,\"stroke_nd\":0,\"max_dot\":2000,\"K\":$3,\"wgam\":1.0,\"dec\":{\"max_jump\":$4,\"max_gap\":8}}"
  BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$Z/mtest/d BT_ALT_TABLE=$Z/mtest/d/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
    LOG=$G/build_$2.log bash cpu.sh 8 $G/build_test.py "$S" /workspace/rogii/subs/$5
  say "file $5: $(grep -v -i warn $G/build_$2.log | grep -E 'md5|differs|Traceback' | tail -1 | cut -c1-200)"
}
REF1=$W/logs/fs_s40_tfocus.log
ALL="d10g d12g d11g e22g g31g"; done_=""; n=0
for m in $ALL; do
  for t in fvall ftest; do until [ -e $R/$m/pred_$t/DONE ]; do sleep 60; done; done
  PN=s56s_$m MEMBERS="$m" bash $K/pipe_genN.sh > $W/logs/pipe_s56s_$m.log 2>&1
  say "$m single: $(grep -h 'held-out CV' $W/logs/pipe_s56s_$m.log | tail -1 | cut -c1-160)"
  if [ "$m" = "d10g" ]; then
    PR=d10gr53f_cst
    TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_d10g_val.log \
      bash cpu.sh 8 $B/rib_dump.py $R/d10g/pred_fvall $B/regions_val_d10.parquet $R/r53_ribc/rib/val_col $R/$PR/pred_fvall $R/r51_rib/rib/val > /dev/null 2>&1
    TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_d10g_test.log \
      bash cpu.sh 8 $B/rib_dump.py $R/d10g/pred_ftest $B/regions_test_d10.parquet $R/r53_ribc/rib/test_col $R/$PR/pred_ftest $R/r51_rib/rib/test > /dev/null 2>&1
    touch $R/$PR/pred_fvall/DONE $R/$PR/pred_ftest/DONE
    PN=s56s_d10gr53f MEMBERS="$PR" bash $K/pipe_genN.sh > $W/logs/pipe_s56s_d10gr53f.log 2>&1
    CUDA_VISIBLE_DEVICES="" /workspace/env/bin/python $B/mk_hybrid.py s56s_d10gr53f $PR s56s_d10g 2>&1 | grep -v -i warn
    say "d10g bundle-treated single: $(grep -h 'held-out CV' $W/logs/pipe_s56s_d10gr53f.log | tail -1 | cut -c1-160)"
    say "   d10t bundle-treated:      $(grep -h 'held-out CV' $W/logs/pipe_s28s_d10tr53f.log 2>/dev/null | tail -1 | cut -c1-160)"
  fi
  done_="$done_ $m"; n=$((n+1))
  # swap: round-1 five with the landed x members in place of their twins
  f=$K/mf_s56w_$n.txt; echo "$HDR" > $f
  for q in d10g d11g d12g g31g e22g; do if [[ " $done_ " == *" $q "* ]]; then line $q x >> $f; else line $q t >> $f; fi; done
  NAME=s56w_$n MF=$f TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s56w_$n.log 2>&1
  say "swap s56w_$n ($done_ for their twins, held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_s56w_$n.log | cut -c1-200)"
  # add: round-1 five + landed x members
  f=$K/mf_s56a_$n.txt; echo "$HDR" > $f
  for q in d10g d11g d12g g31g e22g; do              # family shares kept: weight = family weight x 2 / members present
    b=1; [ "$q" = d10g ] && b=2; k=1; [[ " $done_ " == *" $q "* ]] && k=2; wq=$(( b * 2 / k ))
    line $q t $wq >> $f; [ $k -eq 2 ] && line $q x $wq >> $f
  done
  NAME=s56a_$n MF=$f TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s56a_$n.log 2>&1
  say "add s56a_$n (round-1 five +$done_, held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_s56a_$n.log | cut -c1-200)"
  say "   round-1 five s40_tfocus:              $(grep -h -E '^\[fused\]' $REF1 | tail -1 | cut -c1-200)"
  if [ $n -eq 1 ] || [ $n -eq 3 ] || [ $n -eq 5 ]; then
    NAME=s56a_${n}_t MF=$f TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s56a_${n}_t.log 2>&1
    permode s56a_${n}_t GADD${n}_j256 3.5 256.0 s56a_${n}_pm_j256
    [ $n -eq 5 ] && permode s56a_${n}_t GADD${n}_j256K42 4.2 256.0 s56a_${n}_pm_j256_K42
  fi
done
f=$K/mf_s56_g5.txt; echo "$HDR" > $f; for q in d10g d11g d12g g31g e22g; do line $q x >> $f; done
NAME=s56_g5 MF=$f TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s56_g5.log 2>&1
say "g-only five s56_g5 (held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_s56_g5.log | cut -c1-200)"
NAME=s56_g5_t MF=$f TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s56_g5_t.log 2>&1
permode s56_g5_t G5_j256 3.5 256.0 s56_g5_pm_j256
say "G BUILD DONE"
