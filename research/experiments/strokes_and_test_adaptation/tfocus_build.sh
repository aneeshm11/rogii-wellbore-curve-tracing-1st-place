#!/usr/bin/env bash
# Test-focused self-training round of the production fusion (12-12): members d10t (geometry, bundle-treated), d11h, d12t, g31t, e22t
# (8k steps on the s24 hard-well labels, test wells x2). As each member's dumps land: single pipeline (full); d10t also the bundle
# chain (substituted dumps -> pipeline -> hybrid tables). After each addition: held-out fusion (old members where not yet retrained).
# At the end (or when FINAL_NOW is touched): full fusion on test + stroke build (s33's spec) -> subs/s40_tfocus.
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg; B=/workspace/scratch/bundle; G=/workspace/scratch/g1
say() { echo "$(date -u +%H:%M:%S) $*"; }
declare -A PIPE=([d10t]=s28s_d10t [d11h]=s27s_d11h [d12t]=s28s_d12t [g31t]=s28s_g31t [e22t]=s28s_e22t)
declare -A OLD=([d11h]=s15s_d11 [d12t]=s15s_d12 [g31t]=s19s_g31 [e22t]=s17s_e22)
done_=""
mkmf() {  # <name> : member file with every finished test-focused member in place of its predecessor
  local f=$K/mf_$1.txt
  echo "# name|val_dir|val_table|val_col|test_dir|test_table|test_col|weight" > $f
  if [[ " $done_ " == *" d10t "* ]] && [ -e $R/merged/s28s_d10tr53f/test/cands_s2h.parquet ]; then
    echo "d10tr53fh|$R/merged/s28s_d10tr53f/val|cands_s2h.parquet|s2|$R/merged/s28s_d10tr53f/test|cands_s2h.parquet|s2|2" >> $f
  else
    echo "d10r53fh|$R/merged/s20s_d10r53f/val|cands_s2h.parquet|s2|$R/merged/s20s_d10r53f/test|cands_s2h.parquet|s2|2" >> $f
  fi
  for m in d11h d12t g31t e22t; do
    if [[ " $done_ " == *" $m "* ]]; then p=${PIPE[$m]}; else p=${OLD[$m]}; fi
    echo "$p|$R/merged/$p/val|cands_s2.parquet|s2|$R/merged/$p/test|cands_s2.parquet|s2|1" >> $f
  done
}
for m in d11h d10t d12t g31t e22t; do        # roughly the order in which they land
  for t in fvall ftest; do until [ -e $R/$m/pred_$t/DONE ]; do sleep 60; done; done
  p=${PIPE[$m]}
  if [ "$m" = "d11h" ]; then
    until grep -q "D11H TEST SIDE DONE" $G/prod_eval_d11h.out 2>/dev/null; do sleep 60; done     # its own evaluator builds s27s_d11h
  else
    PN=$p MEMBERS="$m" bash $K/pipe_genN.sh > $W/logs/pipe_$p.log 2>&1
  fi
  say "$m single: $(grep -h 'held-out CV' $W/logs/pipe_$p.log $W/logs/pipe_${p}_full.log 2>/dev/null | tail -1 | cut -c1-160)"
  if [ "$m" = "d10t" ]; then
    PR=d10tr53f_cst
    TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_d10t_val.log \
      bash cpu.sh 8 $B/rib_dump.py $R/d10t/pred_fvall $B/regions_val_d10.parquet $R/r53_ribc/rib/val_col $R/$PR/pred_fvall $R/r51_rib/rib/val > /dev/null 2>&1
    TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_d10t_test.log \
      bash cpu.sh 8 $B/rib_dump.py $R/d10t/pred_ftest $B/regions_test_d10.parquet $R/r53_ribc/rib/test_col $R/$PR/pred_ftest $R/r51_rib/rib/test > /dev/null 2>&1
    say "bundle dumps: val $(grep -v -i warn $W/logs/ribc_dump_d10t_val.log | tail -1 | cut -c1-140) | test $(grep -v -i warn $W/logs/ribc_dump_d10t_test.log | tail -1 | cut -c1-100)"
    touch $R/$PR/pred_fvall/DONE $R/$PR/pred_ftest/DONE
    PN=s28s_d10tr53f MEMBERS="$PR" bash $K/pipe_genN.sh > $W/logs/pipe_s28s_d10tr53f.log 2>&1
    CUDA_VISIBLE_DEVICES="" /workspace/env/bin/python $B/mk_hybrid.py s28s_d10tr53f $PR s28s_d10t 2>&1 | grep -v -i warn
    say "d10t bundle-treated single: $(grep -h 'held-out CV' $W/logs/pipe_s28s_d10tr53f.log | tail -1 | cut -c1-160)"
  fi
  done_="$done_ $m"
  nm=s40_$(echo $done_ | tr ' ' '_')
  mkmf $nm
  NAME=$nm MF=$K/mf_$nm.txt TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_$nm.log 2>&1
  say "fusion $nm (held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_$nm.log | cut -c1-200)"
  say "   reference s24:  $(grep -h -E '^\[fused\]' $W/logs/fs_s24_fuse5g.log | cut -c1-200)"
done
nm=s40_tfocus; mkmf $nm
NAME=$nm MF=$K/mf_$nm.txt TAU=0.35 FILL=1 bash $K/fuse_final.sh > $W/logs/fz_$nm.log 2>&1
say "full fusion $nm: $(grep -h -E '^\[fused\]' $W/logs/fs_$nm.log | cut -c1-200)"
Z=/workspace/scratch/fs/$nm
SPEC='{"tag":"TF_s40","kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.7,"wgam":1.0,"dec":{"max_jump":512.0,"max_gap":8}}'
BT_PRED=$Z/mtest/d BT_TABLE=$Z/mtest/d/fusedf.parquet BT_COL=f BT_REF=/workspace/rogii/subs/$nm/submission.csv.zip SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
  LOG=$G/tf_build.log bash cpu.sh 8 $G/build_test.py "$SPEC" /workspace/rogii/subs/s40_tfocus_strokes
say "test file: $(grep -v -i warn $G/tf_build.log | grep -E 'md5|differs|Traceback|identical' | tail -2 | cut -c1-260)"
say "TFOCUS BUILD DONE"
