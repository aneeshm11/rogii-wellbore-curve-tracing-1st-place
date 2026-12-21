#!/usr/bin/env bash
# prep_quick.sh <new package name> : fills the work folder of a new package run with the finished, identical intermediate results of the run of final_s92
#  (merged dumps as hard links, tables as real copies, so nothing of the old run can be overwritten)
set -uo pipefail
N=$1; S=/workspace/scratch/repro_run/final_s92; T=/workspace/scratch/repro_run/$N; mkdir -p $T/work/runs/merged $T/work/s2 $T/work/logs $T/tmp/fx $T/tmp/dup $T/out
cpdir() { # <source dir> <target dir>
  mkdir -p $2; find $1 -maxdepth 1 -name "*.npz" -print0 | xargs -0 -n 200 cp -l -t $2 2>/dev/null; for f in DONE cands.parquet ${3:-}; do [ -e $1/$f ] && cp $1/$f $2/$f; done; }
for pn in s13s_d10 s15s_d11 s15s_d12 s19s_g31 s17s_e22 s28s_d10t s52s_d10x s27s_d11h s28s_d12t s28s_g31t s28s_e22t s20s_d10r53f s28s_d10tr53f s52s_d10xr53f; do for w in val test; do cpdir $S/work/runs/merged/$pn/$w $T/work/runs/merged/$pn/$w "cands_s2.parquet cands_s2h.parquet"; done; mkdir -p $T/work/s2/$pn; cp $S/work/s2/$pn/* $T/work/s2/$pn/ 2>/dev/null; done
for w in val test; do cpdir $S/work/runs/merged/s60s_i02/$w $T/work/runs/merged/s60s_i02/$w cands_s2.parquet; done; mkdir -p $T/work/s2/s60s_i02; cp $S/work/s2/s60s_i02/* $T/work/s2/s60s_i02/
for m in d10r53f_cst d10tr53f_cst d10xr53f_cst; do mkdir -p $T/work/runs/$m; for t in fvall ftest; do [ -e $T/work/runs/$m/pred_$t ] || ln -s $S/work/runs/$m/pred_$t $T/work/runs/$m/pred_$t; done; done
W=/workspace/rogii/work/runs/merged; for x in x09 x06; do for w in val new; do [ -e $W/$x/$w/cands.parquet ] && cpdir $W/$x/$w $T/work/runs/merged/$x/$w && touch $T/work/runs/merged/$x/$w/DONE; done; done
for pn in s28s_d10t s52s_d10x s27s_d11h s28s_d12t s28s_g31t s28s_e22t; do cpdir $S/work/runs/merged/${pn}_fmask/test $T/work/runs/merged/${pn}_fmask/test; done
cp /workspace/scratch/fx/inkall.parquet $T/tmp/fx/inkall.parquet; cp $S/tmp/dup/*.parquet $S/tmp/dup/*.json $S/tmp/dup/*.txt $T/tmp/dup/ 2>/dev/null; [ -e $T/tmp/dup/store ] || ln -s $S/tmp/dup/store $T/tmp/dup/store
du -sh $T/work/runs/merged | cut -f1; ls $T/work/runs/merged | wc -l
