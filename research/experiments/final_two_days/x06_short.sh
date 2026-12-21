#!/usr/bin/env bash
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/fx; M=$R/merged/x06/new; OLD='{"wide":4.0,"sx":0,"sy":0}'; say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $R/x06_s302/pred_fx0/DONE ] && [ -e $R/x06_s302/pred_fx1/DONE ]; do sleep 3; done; mkdir -p $R/x06_s302/pred_fx $M
for h in 0 1; do for f in $R/x06_s302/pred_fx$h/*.npz; do ln -sf $f $R/x06_s302/pred_fx/; done; done; say "dumps linked: $(ls $R/x06_s302/pred_fx/*.npz | wc -l) wells"
LOG=$X/x06_m.log MIN_PROB=0.05 bash cpu.sh 9 tools/merge_dumps.py $M '{"f_min":0.6,"views":[1]}' $R/x06_s302/pred_fx; say merged
for i in 0 1 2; do MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x06_t$i.log bash cpu.sh 9 tools/stage2.py tpart $M $i 3 & done; wait; MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x06_t.log bash cpu.sh 2 tools/stage2.py tmerge $M 3; touch $M/DONE; say "X06 TABLE DONE"
