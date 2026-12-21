#!/usr/bin/env bash
# x06 on b12 -> candidate table (the same steps as for x09)
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/fx; M=$R/merged/x06/val; OLD='{"wide":4.0,"sx":0,"sy":0}'
until [ -e $R/x06_s302/pred_fvall/DONE ]; do sleep 5; done; mkdir -p $M
LOG=$X/x06v_m.log MIN_PROB=0.05 bash cpu.sh 9 tools/merge_dumps.py $M '{"f_min":0.6,"views":[1]}' $R/x06_s302/pred_fvall; echo "$(date -u +%H:%M:%S) merged"
for i in 0 1; do MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x06v_t$i.log bash cpu.sh 9 tools/stage2.py tpart $M $i 2 & done; wait; MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x06v_t.log bash cpu.sh 2 tools/stage2.py tmerge $M 2; echo "$(date -u +%H:%M:%S) X06VAL DONE"
