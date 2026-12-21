#!/usr/bin/env bash
# Production retrains on the s24 hard-well labels, evaluated as they land: single pipeline (b12 CV + test side), then the
# s24 five-model fusion with (a) this member alone swapped in and (b) ALL retrained members so far swapped in - held-out only.
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg
say() { echo "$(date -u +%H:%M:%S) $*"; }
declare -A OLD=([d11h]=s15s_d11 [d12h]=s15s_d12 [g31h]=s19s_g31 [e22h]=s17s_e22)
have=""
for m in d11h d12h g31h e22h; do
  for t in fvall ftest; do until [ -e $R/$m/pred_$t/DONE ]; do sleep 60; done; done
  say "$m dumps: $(ls $R/$m/pred_fvall | grep -c npz) / $(ls $R/$m/pred_ftest | grep -c npz)"
  PN=s26s_$m MEMBERS="$m" bash $K/pipe_genN.sh > $W/logs/pipe_s26s_$m.log 2>&1
  say "single s26s_$m: $(grep -h 'held-out CV' $W/logs/pipe_s26s_$m.log | tail -1 | cut -c1-170)"
  o=${OLD[$m]}; say "   (old ${o}: $(grep -h '^BEST' $W/logs/pg_${o}_cv.log 2>/dev/null | tail -1 | cut -c1-150))"
  have="$have $m"
  for mode in only all; do
    if [ $mode = only ]; then set="$m"; nm=s34o_$m; else set="$have"; nm=s34a_$(echo $have | tr ' ' '_'); fi
    cp $K/mf_s24_fuse5g.txt $K/mf_$nm.txt
    for x in $set; do ox=${OLD[$x]}; sed -i "s|^${ox}|s26s_${x}|; s|runs/merged/${ox}/|runs/merged/s26s_${x}/|g" $K/mf_$nm.txt; done
    NAME=$nm MF=$K/mf_$nm.txt TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_$nm.log 2>&1
    say "fusion $nm (held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_$nm.log | cut -c1-200)"
    [ $mode = only ] && [ "$have" = " $m" ] && break        # first member: 'all' = 'only'
  done
done
say "reference s24 fused: $(grep -h -E '^\[fused\]' $W/logs/fs_s24_fuse5g.log | cut -c1-200)"
say "PROD EVAL ALL DONE"
