#!/usr/bin/env bash
# Round 2 of test-focused self-training (12-13): d10u (geometry, bundle-treated), d12u, d11u, e22u, g31u (6k steps from the round-1
# members on pseudo/s40_carve_pm, test wells x2). As each member's dumps land: single pipeline; d10u also the bundle chain; held-out
# fusion with round-1 members where round 2 is not done yet. After d12u: early per-mode file. After all five: full fusion s50_tf2 and
# per-mode files (1-bit wells from s24): joins 256 K3.5 / 256 K4.2 / 512 K3.45 -> subs/s50_*.
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg; B=/workspace/scratch/bundle; G=/workspace/scratch/g1
say() { echo "$(date -u +%H:%M:%S) $*"; }
declare -A PIPE=([d10u]=s50s_d10u [d11u]=s50s_d11u [d12u]=s50s_d12u [g31u]=s50s_g31u [e22u]=s50s_e22u)
declare -A OLD=([d11u]=s27s_d11h [d12u]=s28s_d12t [g31u]=s28s_g31t [e22u]=s28s_e22t)
done_=""
mkmf() {
  local f=$K/mf_$1.txt
  echo "# name|val_dir|val_table|val_col|test_dir|test_table|test_col|weight" > $f
  if [[ " $done_ " == *" d10u "* ]] && [ -e $R/merged/s50s_d10ur53f/test/cands_s2h.parquet ]; then
    echo "d10ur53fh|$R/merged/s50s_d10ur53f/val|cands_s2h.parquet|s2|$R/merged/s50s_d10ur53f/test|cands_s2h.parquet|s2|2" >> $f
  else
    echo "d10tr53fh|$R/merged/s28s_d10tr53f/val|cands_s2h.parquet|s2|$R/merged/s28s_d10tr53f/test|cands_s2h.parquet|s2|2" >> $f
  fi
  for m in d11u d12u g31u e22u; do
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
for m in d10u d12u d11u e22u g31u; do
  for t in fvall ftest; do until [ -e $R/$m/pred_$t/DONE ]; do sleep 60; done; done
  p=${PIPE[$m]}
  PN=$p MEMBERS="$m" bash $K/pipe_genN.sh > $W/logs/pipe_$p.log 2>&1
  say "$m single: $(grep -h 'held-out CV' $W/logs/pipe_$p.log | tail -1 | cut -c1-160)"
  if [ "$m" = "d10u" ]; then
    PR=d10ur53f_cst
    TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_d10u_val.log \
      bash cpu.sh 8 $B/rib_dump.py $R/d10u/pred_fvall $B/regions_val_d10.parquet $R/r53_ribc/rib/val_col $R/$PR/pred_fvall $R/r51_rib/rib/val > /dev/null 2>&1
    TRANSPLANT=1 TR_MODES=rgb,rgba C_NEW=2.0 U_PC=0.3 SUB_MODES=rgb,rgba,pal FAM_SET=all MIN_PROB=0 LOG=$W/logs/ribc_dump_d10u_test.log \
      bash cpu.sh 8 $B/rib_dump.py $R/d10u/pred_ftest $B/regions_test_d10.parquet $R/r53_ribc/rib/test_col $R/$PR/pred_ftest $R/r51_rib/rib/test > /dev/null 2>&1
    touch $R/$PR/pred_fvall/DONE $R/$PR/pred_ftest/DONE
    PN=s50s_d10ur53f MEMBERS="$PR" bash $K/pipe_genN.sh > $W/logs/pipe_s50s_d10ur53f.log 2>&1
    CUDA_VISIBLE_DEVICES="" /workspace/env/bin/python $B/mk_hybrid.py s50s_d10ur53f $PR s50s_d10u 2>&1 | grep -v -i warn
    say "d10u bundle-treated single: $(grep -h 'held-out CV' $W/logs/pipe_s50s_d10ur53f.log | tail -1 | cut -c1-160)"
  fi
  done_="$done_ $m"
  nm=s50_$(echo $done_ | tr ' ' '_')
  mkmf $nm
  NAME=$nm MF=$K/mf_$nm.txt TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_$nm.log 2>&1
  say "fusion $nm (held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_$nm.log | cut -c1-200)"
  say "   round-1 s40_tfocus:   $(grep -h -E '^\[fused\]' $W/logs/fs_s40_tfocus.log | tail -1 | cut -c1-200)"
  if [ "$m" = "d12u" ]; then                                   # early file: d10u + d12u in round 2, the other three round 1
    cp $K/mf_$nm.txt $K/mf_s50_early.txt
    NAME=s50_early MF=$K/mf_s50_early.txt TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s50_early.log 2>&1
    permode s50_early TF2e_j256 3.5 256.0 s50_early_pm_j256
  fi
done
nm=s50_tf2; mkmf $nm
NAME=$nm MF=$K/mf_$nm.txt TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $W/logs/fz_$nm.log 2>&1
say "full fusion $nm test side done"
permode s50_tf2 TF2_j256 3.5 256.0 s50_tf2_pm_j256
permode s50_tf2 TF2_j256K42 4.2 256.0 s50_tf2_pm_j256_K42
permode s50_tf2 TF2_j512 3.45 512.0 s50_tf2_pm_j512
say "TF2 BUILD DONE"
