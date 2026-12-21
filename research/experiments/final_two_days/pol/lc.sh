#!/usr/bin/env bash
cd /workspace/rogii/work; W=$PWD; R=$W/runs; X=/workspace/scratch/fx; M=$R/merged/x03b/new; OLD='{"wide":4.0,"sx":0,"sy":0}'; mkdir -p $M
LOG=$X/x03b_m.log MIN_PROB=0.05 bash cpu.sh 9 tools/merge_dumps.py $M '{"f_min":0.6,"views":[1]}' $R/x03_s303/pred_fx2
for i in 0 1; do MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x03b_t$i.log bash cpu.sh 9 tools/stage2.py tpart $M $i 2 & done; wait; MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x03b_t.log bash cpu.sh 2 tools/stage2.py tmerge $M 2; touch $M/DONE; echo "$(date -u +%H:%M:%S) X03B TABLE DONE"
run() { LOG=$X/pol/lc_$1_$2_$3.log bash cpu.sh 8 $X/pol/lc.py $1 $2 $3; }
(run x09 600 0; run x09 1200 1; run x09 0 0; run x09 1200 0) & sleep 2; (run x06 600 0; run x06 1200 1; run x06 0 0; run x06 1200 0) & sleep 2; (run x09 -1 0; run x09 300 0; run x09 600 1; run x09 1800 0) & sleep 2; (run x06 -1 0; run x06 300 0; run x06 600 1; run x06 1800 0) & wait; echo "$(date -u +%H:%M:%S) LEARNING CURVE DONE"
