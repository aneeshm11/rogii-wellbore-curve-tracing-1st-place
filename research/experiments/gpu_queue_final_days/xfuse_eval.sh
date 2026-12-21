#!/usr/bin/env bash
# stroke-frame held-out scores of the cross-family rules on a merged held-out dir:  bash xfuse_eval.sh <fusion name> <n lineage> <lineage weights> "<rule columns>"
set -uo pipefail
W=/workspace/rogii/work; cd $W; G=/workspace/scratch/g1; X=/workspace/scratch/gpu2
Z=/workspace/scratch/fs/$1/mval/d
S35='"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0,"dec":{"max_jump":256.0,"max_gap":8}'
LOG=$X/xfuse_$1.log bash cpu.sh 8 $X/xfuse.py $Z $2 $3; grep -v -i warn $X/xfuse_$1.log | tail -24 | cut -c1-200
for c in $4; do
  G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/xfused.parquet G1_ALT_COL=$c SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$X/xvar_$1_$c.log bash cpu.sh 8 $G/variants_g1.py "[{\"tag\":\"X_$1_$c\",$S35}]"
  echo "$(date -u +%H:%M:%S) RULE $c: $(grep -v -i warn $X/xvar_$1_$c.log | grep rew | tail -1 | cut -c1-140)"
done
echo "$(date -u +%H:%M:%S) XFUSE EVAL $1 DONE"
