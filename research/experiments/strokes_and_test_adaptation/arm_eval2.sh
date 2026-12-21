#!/usr/bin/env bash
# Evaluate every yardstick arm as soon as its dumps land (any order): b12-fitted keep/drop (held-out CV) applied to the 925
# held-out-family wells, official per-well scores on both sets, paired comparisons vs hf_r0 and vs hf_sth (single-variable).
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; G=/workspace/scratch/g1
say() { echo "$(date -u +%H:%M:%S) $*"; }
ARMS="hf_sth hf_stp hf_bp hf_dash hf_sth2 hf_stm"
until [ -e $G/res/yard_hf_r0.parquet ] && [ -e $G/res/yard_hf_r0_b12.parquet ]; do sleep 60; done
declare -A DONE_=()
while true; do
  left=0
  for A in $ARMS; do
    [ -n "${DONE_[$A]:-}" ] && continue
    left=$((left + 1))
    [ -e $R/$A/pred_fvall/DONE ] && [ -e $R/$A/pred_fhf/DONE ] || continue
    say "$A dumps present: $(ls $R/$A/pred_fvall | grep -c npz) / $(ls $R/$A/pred_fhf | grep -c npz)"
    PN=${A}v MEMBERS="$A" TAGT=fhf bash /workspace/scratch/pkg/pipe_genN.sh > $W/logs/pipe_${A}v.log 2>&1
    say "pipeline ${A}v: $(grep -h 'held-out CV' $W/logs/pipe_${A}v.log | tail -1 | cut -c1-160)"
    SUB_NDIGITS=1 MIN_PROB=0 FAM_SET=all LOG=$G/hfscore_$A.log bash cpu.sh 8 $G/hf_score.py $R/merged/${A}v/test $R/merged/${A}v/test/cands_s2.parquet s2 0.35 /workspace/scratch/plan/hf925_ids.parquet $G/res/yard_$A.parquet
    SUB_NDIGITS=1 MIN_PROB=0 FAM_SET=all LOG=$G/hfscore_${A}_b12.log bash cpu.sh 8 $G/hf_score.py $R/merged/${A}v/val $R/merged/${A}v/val/cands_s2.parquet s2 0.35 /workspace/scratch/plan/b12_ids.parquet $G/res/yard_${A}_b12.parquet
    say "$A on 925: $(grep -h 'wells scored' $G/hfscore_$A.log | tail -1 | cut -c1-200)"
    /workspace/env/bin/python -I $G/yard_cmp.py $A hf_r0 2>&1 | grep -v -i warn
    if [ "$A" != "hf_sth" ] && [ -e $G/res/yard_hf_sth.parquet ]; then /workspace/env/bin/python -I $G/yard_cmp.py $A hf_sth 2>&1 | grep -v -i warn; fi
    DONE_[$A]=1; say "$A evaluated"
  done
  [ $left -eq 0 ] && break
  sleep 60
done
say "final single-variable table (each arm vs hf_sth):"
for A in hf_stp hf_bp hf_dash hf_sth2 hf_stm; do [ -e $G/res/yard_$A.parquet ] && /workspace/env/bin/python -I $G/yard_cmp.py $A hf_sth 2>&1 | grep -v -i warn; done
say "ARM EVAL2 DONE"
