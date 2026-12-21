#!/usr/bin/env bash
# Yardstick driver v2 (CPU), 12-11 ~17:20: after hf_r0's dumps -> b12-fitted keep/drop applied to the 925 held-out-family
# wells (hf_r0v) and to test (hf_r0t, reusing hf_r0v's held-out side) -> official scores -> pseudo-label sets ->
# single-variable arms appended to BOTH GPU plans (all fine-tuned 13k steps from hf_r0, lr 1e-4, exclusion kept):
#   GPU 4: hf_sth (hard-well labels = production-style recipe), hf_stp (plain labels), hf_sth2 (seed replicate), hf_stm (no unseen images)
#   GPU 3 (after hf_r1): hf_bp (sth + 1-bit / palette boost x4), hf_dash (sth + dash augmentation p 0.15)
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; G=/workspace/scratch/g1; PS=$W/pseudo; Q=/workspace/scratch/q1211
say() { echo "$(date -u +%H:%M:%S) $*"; }
for t in fvall fhf; do until [ -e $R/hf_r0/pred_$t/DONE ]; do sleep 30; done; done     # the test dump is only needed for step 2
say "dumps of hf_r0 present: $(ls $R/hf_r0/pred_fvall | grep -c npz) / $(ls $R/hf_r0/pred_fhf | grep -c npz)"
# 1) b12 keep/drop (held-out CV) + applied to the 925 held-out-family wells
PN=hf_r0v MEMBERS="hf_r0" TAGT=fhf bash /workspace/scratch/pkg/pipe_genN.sh > $W/logs/pipe_hf_r0v.log 2>&1
say "pipeline hf_r0v: $(grep -h 'held-out CV' $W/logs/pipe_hf_r0v.log | tail -1 | cut -c1-160)"
# 2) test side for the pseudo-labels (held-out side copied from hf_r0v: no second merge / table build), scores in parallel
rm -rf $R/merged/hf_r0t; mkdir -p $R/merged/hf_r0t; cp -a $R/merged/hf_r0v/val $R/merged/hf_r0t/val
( until [ -e $R/hf_r0/pred_ftest/DONE ]; do sleep 30; done; PN=hf_r0t MEMBERS="hf_r0" TAGT=ftest bash /workspace/scratch/pkg/pipe_genN.sh > $W/logs/pipe_hf_r0t.log 2>&1 ) &
SUB_NDIGITS=1 MIN_PROB=0 FAM_SET=all LOG=$G/hfscore_hf_r0.log bash cpu.sh 8 $G/hf_score.py $R/merged/hf_r0v/test $R/merged/hf_r0v/test/cands_s2.parquet s2 0.35 /workspace/scratch/plan/hf925_ids.parquet $G/res/yard_hf_r0.parquet
say "yardstick R0 on 925 wells: $(grep -h 'wells scored' $G/hfscore_hf_r0.log | tail -1 | cut -c1-220)"
SUB_NDIGITS=1 MIN_PROB=0 FAM_SET=all LOG=$G/hfscore_hf_r0_b12.log bash cpu.sh 8 $G/hf_score.py $R/merged/hf_r0v/val $R/merged/hf_r0v/val/cands_s2.parquet s2 0.35 /workspace/scratch/plan/b12_ids.parquet $G/res/yard_hf_r0_b12.parquet
say "yardstick R0 on b12 (OOF keep/drop): $(grep -h 'wells scored' $G/hfscore_hf_r0_b12.log | tail -1 | cut -c1-220)"
wait
say "pipeline hf_r0t (test side): $(tail -1 $W/logs/pipe_hf_r0t.log | cut -c1-120)"
[ -e $R/merged/hf_r0t/test/cands_s2.parquet ] || { say "hf_r0t test table MISSING - stop"; exit 1; }
# 3) pseudo-label sets (hi 0.6 / lo 0.2 as production; 'carve' keeps the clean tracks of hard wells)
for v in plain carve; do
  K='{"col":"s2","table":"cands_s2.parquet","hi":0.6,"lo":0.2}'; [ $v = carve ] && K='{"col":"s2","table":"cands_s2.parquet","hi":0.6,"lo":0.2,"carve":true}'
  LOG=$W/logs/yps_${v}_val.log bash cpu.sh 8 tools/make_pseudo.py $R/merged/hf_r0v/val $PS/yd_${v}_val "$K" &
  LOG=$W/logs/yps_${v}_hf.log bash cpu.sh 8 tools/make_pseudo.py $R/merged/hf_r0v/test $PS/yd_${v}_hf "$K" &
  LOG=$W/logs/yps_${v}_test.log bash cpu.sh 8 tools/make_pseudo.py $R/merged/hf_r0t/test $PS/yd_${v}_test "$K" &
  wait
done
bash cpu.sh 2 tools/pseudo_merge.py $PS/yd_minus val=$PS/yd_plain_val test=$PS/yd_plain_test > $W/logs/yps_merge_minus.log 2>&1
bash cpu.sh 2 tools/pseudo_merge.py $PS/yd_plus val=$PS/yd_plain_val test=$PS/yd_plain_test hf=$PS/yd_plain_hf > $W/logs/yps_merge_plus.log 2>&1
bash cpu.sh 2 tools/pseudo_merge.py $PS/yd_plushard val=$PS/yd_carve_val test=$PS/yd_carve_test hf=$PS/yd_carve_hf > $W/logs/yps_merge_plushard.log 2>&1
for s in yd_minus yd_plus yd_plushard; do
  [ -e $PS/$s/wells.parquet ] || { say "pseudo set $s MISSING - stop"; exit 1; }
  say "pseudo set $s: $(/workspace/env/bin/python -I -c "import pandas as pd; w = pd.read_parquet('$PS/$s/wells.parquet'); print(len(w), 'wells', w.src.value_counts().to_dict(), 'clean>=0.5', int((w.clean_frac >= 0.5).sum()), 'clean>=0.2', int((w.clean_frac >= 0.2).sum()))")"
done
# 4) single-variable arms
EX='"exclude_ids":"/workspace/scratch/plan/hf925_ids.parquet"'; I="\"init\":\"$R/hf_r0/final.pt\",\"lr\":0.0001,\"warmup\":300"
H="\"pseudo\":\"$PS/yd_plushard\",\"pseudo_min_clean\":0.2"
printf '%s\n' "train hf_sth hf_r0 13000 {$I,$EX,$H,\"seed\":111}" "dump hf_sth fvall,fhf" \
  "train hf_stp hf_r0 13000 {$I,$EX,\"pseudo\":\"$PS/yd_plus\",\"seed\":111}" "dump hf_stp fvall,fhf" \
  "train hf_sth2 hf_r0 13000 {$I,$EX,$H,\"seed\":112}" "dump hf_sth2 fvall,fhf" \
  "train hf_stm hf_r0 13000 {$I,$EX,\"pseudo\":\"$PS/yd_minus\",\"seed\":111}" "dump hf_stm fvall,fhf" >> $Q/plan_g4b.txt
printf '%s\n' "train hf_bp hf_r0 13000 {$I,$EX,$H,\"seed\":111,\"mode_boost\":{\"bw\":4.0,\"pal\":4.0}}" "dump hf_bp fvall,fhf" \
  "train hf_dash hf_r0 13000 {$I,$EX,$H,\"seed\":111,\"p_dash\":0.15}" "dump hf_dash fvall,fhf" >> $Q/plan_g3.txt
say "arms appended: GPU 4 hf_sth, hf_stp, hf_sth2, hf_stm | GPU 3 (after hf_r1) hf_bp, hf_dash"
say "YARD DRIVER DONE"
