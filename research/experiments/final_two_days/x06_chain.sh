#!/usr/bin/env bash
# 12-20: waits for the dumps of x06_s302 on its 1,500 unseen wells -> merge, candidate table, keep/drop scores (model of the same recipe, fitted on b12) -> kept-curve frame ->
# strip table -> selector trained on b12 + these wells, scored out of fold on b12.  Output: fx/x09_result.txt
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/fx; M=$R/merged/x06/new; F=/workspace/scratch/fs/x06_new; OLD='{"wide":4.0,"sx":0,"sy":0}'; PY=/workspace/env/bin/python
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $R/x06_s302/pred_fx0/DONE ] && [ -e $R/x06_s302/pred_fx1/DONE ]; do sleep 20; done; mkdir -p $R/x06_s302/pred_fx $M $F
for h in 0 1; do for f in $R/x06_s302/pred_fx$h/*.npz; do ln -sf $f $R/x06_s302/pred_fx/; done; done; say "dumps linked: $(ls $R/x06_s302/pred_fx/*.npz | wc -l) wells"
LOG=$X/x06_m.log MIN_PROB=0.05 bash cpu.sh 9 tools/merge_dumps.py $M '{"f_min":0.6,"views":[1]}' $R/x06_s302/pred_fx
for i in 0 1 2; do MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x06_t$i.log bash cpu.sh 9 tools/stage2.py tpart $M $i 3 & done; wait; MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x06_t.log bash cpu.sh 2 tools/stage2.py tmerge $M 3
MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x06_a.log bash cpu.sh 9 tools/stage2.py apply $M /workspace/rogii/subs/s60s_i02/stage2.txt; say "$(grep scored $X/x06_a.log | tail -1 | cut -c1-140)"
MIN_PROB=0 SUB_NDIGITS=1 FAM_SET=all LOG=$X/x06_r.log bash cpu.sh 9 tools/rescore_dump.py $M $M/cands_s2.parquet s2 $F 0.02
$PY -I -c "
import pandas as pd
d = pd.concat([pd.read_csv(f'/workspace/rogii/data/train_curves_{p}.csv', dtype={'id': str}) for p in ('b06','b07','b08')]); d[['id','curves','zone']].to_parquet('$X/sol_x06.parquet'); print(len(d), 'annotated wells')"
bash $X/frame_strips.sh x06 $F $X/sol_x06.parquet
say "X06 CHAIN DONE"
