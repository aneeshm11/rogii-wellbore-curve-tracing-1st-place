#!/usr/bin/env bash
# 12-20: waits for the dumps of x09_s301 on its 1,499 unseen wells -> merge, candidate table, keep/drop scores (model of the same recipe, fitted on b12) -> kept-curve frame ->
# strip table -> selector trained on b12 + these wells, scored out of fold on b12.  Output: fx/x09_result.txt
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/fx; M=$R/merged/x09/new; F=/workspace/scratch/fs/x09_new; OLD='{"wide":4.0,"sx":0,"sy":0}'; PY=/workspace/env/bin/python
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $R/x09_s301/pred_fx0/DONE ] && [ -e $R/x09_s301/pred_fx1/DONE ]; do sleep 20; done; mkdir -p $R/x09_s301/pred_fx $M $F
for h in 0 1; do for f in $R/x09_s301/pred_fx$h/*.npz; do ln -sf $f $R/x09_s301/pred_fx/; done; done; say "dumps linked: $(ls $R/x09_s301/pred_fx/*.npz | wc -l) wells"
LOG=$X/x09_m.log MIN_PROB=0.05 bash cpu.sh 9 tools/merge_dumps.py $M '{"f_min":0.6,"views":[1]}' $R/x09_s301/pred_fx
for i in 0 1 2; do MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x09_t$i.log bash cpu.sh 9 tools/stage2.py tpart $M $i 3 & done; wait; MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x09_t.log bash cpu.sh 2 tools/stage2.py tmerge $M 3
MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x09_a.log bash cpu.sh 9 tools/stage2.py apply $M /workspace/rogii/subs/s60s_i02/stage2.txt; say "$(grep scored $X/x09_a.log | tail -1 | cut -c1-140)"
MIN_PROB=0 SUB_NDIGITS=1 FAM_SET=all LOG=$X/x09_r.log bash cpu.sh 9 tools/rescore_dump.py $M $M/cands_s2.parquet s2 $F 0.02
$PY -I -c "
import pandas as pd
d = pd.concat([pd.read_csv(f'/workspace/rogii/data/train_curves_{p}.csv', dtype={'id': str}) for p in ('b09','b10','b11')]); d[['id','curves','zone']].to_parquet('$X/sol_x09.parquet'); print(len(d), 'annotated wells')"
bash $X/frame_strips.sh x09 $F $X/sol_x09.parquet
# 1) the selector of the submitted file (trained on b12 only) applied to these unseen wells; 2) cross-validation inside the new wells and 3) b12 scored with the new wells as extra training data, old / all inputs
bash $X/x09_evals.sh > $X/x09_result.txt 2>&1
say "X09 CHAIN DONE"
