#!/usr/bin/env bash
# CPU: does a consensus merge of these held-out dumps beat the single models? merge -> table -> 5-fold second stage.
# Environment: TAG, MV (space-separated held-out dump folders, strongest first), MF (floor at merge)
set -uo pipefail
W=/workspace/rogii/work; cd $W; M=/workspace/scratch/mcv_$TAG; rm -rf $M
n=$(echo $MV | wc -w); views=$(/workspace/env/bin/python -I -c "print([1]*$n)")
export LOG=$W/logs/mcv_$TAG.log; : > "$LOG"
MIN_PROB=${MF:-0} bash cpu.sh 8 tools/merge_dumps.py $M "{\"f_min\":${FMIN:-0.6},\"views\":$views${MOPT:-}}" $MV
for i in 0 1 2; do bash cpu.sh 8 tools/stage2.py tpart $M $i 3 & done; wait
bash cpu.sh 2 tools/stage2.py tmerge $M 3
S2_PARAMS='{"n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}' bash cpu.sh 8 tools/stage2.py cv $M 5
echo "MCV $TAG FINISHED $(date -u +%H:%M:%S)" >> "$LOG"
