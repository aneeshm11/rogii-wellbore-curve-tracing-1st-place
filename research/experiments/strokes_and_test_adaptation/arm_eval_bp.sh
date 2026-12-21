#!/usr/bin/env bash
# Overnight evaluation of the self-training arms as their dumps land (CPU): keep/drop fitted on b12 (held-out CV) and
# applied to the 925 held-out-family wells, official per-well scores on both, paired comparison against hf_r0.
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; G=/workspace/scratch/g1
say() { echo "$(date -u +%H:%M:%S) $*"; }
for A in hf_bp; do
  for t in fvall fhf; do until [ -e $R/$A/pred_$t/DONE ]; do sleep 60; done; done
  until [ -e $G/res/yard_hf_r0.parquet ] && [ -e $G/res/yard_hf_r0_b12.parquet ]; do sleep 60; done
  say "$A dumps present: $(ls $R/$A/pred_fvall | grep -c npz) / $(ls $R/$A/pred_fhf | grep -c npz)"
  PN=${A}v MEMBERS="$A" TAGT=fhf bash /workspace/scratch/pkg/pipe_genN.sh > $W/logs/pipe_${A}v.log 2>&1
  say "pipeline ${A}v: $(grep -h 'held-out CV' $W/logs/pipe_${A}v.log | tail -1 | cut -c1-160)"
  SUB_NDIGITS=1 MIN_PROB=0 FAM_SET=all LOG=$G/hfscore_$A.log bash cpu.sh 8 $G/hf_score.py $R/merged/${A}v/test $R/merged/${A}v/test/cands_s2.parquet s2 0.35 /workspace/scratch/plan/hf925_ids.parquet $G/res/yard_$A.parquet
  SUB_NDIGITS=1 MIN_PROB=0 FAM_SET=all LOG=$G/hfscore_${A}_b12.log bash cpu.sh 8 $G/hf_score.py $R/merged/${A}v/val $R/merged/${A}v/val/cands_s2.parquet s2 0.35 /workspace/scratch/plan/b12_ids.parquet $G/res/yard_${A}_b12.parquet
  say "$A on 925: $(grep -h 'wells scored' $G/hfscore_$A.log | tail -1 | cut -c1-200)"
  /workspace/env/bin/python -I $G/yard_cmp.py $A 2>&1 | grep -v -i warn
  say "$A evaluated"
done
say "BP EVAL DONE"
/workspace/env/bin/python -I /workspace/scratch/g1/yard_cmp.py hf_bp hf_sth 2>&1 | grep -v -i warn
