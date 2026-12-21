#!/usr/bin/env bash
# 12-19: CPU side of the single-copy run for dump tag $1: per member merge -> candidate table -> keep/drop scores; then the
# six-member fusion with fill -> fs/s64_$1/mtest/d/{fused,fusedf}.parquet
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg; X=/workspace/scratch/dup; TAG=$1
OLD='{"wide":4.0,"sx":0,"sy":0}'; say() { echo "$(date -u +%H:%M:%S) $*"; }
pipe() { m=$1; pn=$2; M=$R/merged/${pn}_$TAG; mkdir -p $M
  until [ -e $R/$m/pred_$TAG/DONE ]; do sleep 15; done
  [ -e $M/DONE ] || { LOG=$X/mp_${pn}_${TAG}_m.log MIN_PROB=0.05 bash cpu.sh 8 tools/merge_dumps.py $M '{"f_min":0.6,"views":[1]}' $R/$m/pred_$TAG && touch $M/DONE; }
  [ -e $M/cands.parquet ] || { for i in 0 1 2; do MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/mp_${pn}_${TAG}_t$i.log bash cpu.sh 8 tools/stage2.py tpart $M $i 3 & done; wait
     MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/mp_${pn}_${TAG}_t.log bash cpu.sh 2 tools/stage2.py tmerge $M 3; }
  LOG=$X/mp_${pn}_${TAG}_s.log bash cpu.sh 8 $X/mask_score.py $M $R/merged/$pn/val /workspace/rogii/subs/$pn/stage2.txt
  say "$pn: $(grep -v -i warn $X/mp_${pn}_${TAG}_s.log | tail -1 | cut -c1-140)"
}
MF=$K/mf_s64_$TAG.txt; : > $MF
for a in "d10t s28s_d10t" "d10x s52s_d10x" "d11h s27s_d11h" "d12t s28s_d12t" "g31t s28s_g31t" "e22t s28s_e22t"; do
  set -- $a; pipe $1 $2; M=$R/merged/${2}_$TAG
  echo "${2}_$TAG|$M|cands_s2.parquet|s2|$M|cands_s2.parquet|s2|2" >> $MF
done
NAME=s64_$TAG MF=$MF TAU=0.35 FILL=1 SKIPVAL=1 bash $K/fuse_final.sh > $X/fz_s64_$TAG.log 2>&1
ls -la /workspace/scratch/fs/s64_$TAG/mtest/d/fusedf.parquet 2>&1 | cut -c1-140
say "MASK PIPE $TAG DONE"
