#!/usr/bin/env bash
# CPU: early read of a model from its held-out dump alone (before the test dump exists): table, 5-fold second stage,
# end-cut evaluation, in a symlinked view so the main pipeline's files are not touched. Environment: PV (dump), TAG
set -uo pipefail
W=/workspace/rogii/work; cd $W; D=/workspace/scratch/early_$TAG
until [ -e "$PV/DONE" ]; do sleep 15; done
rm -rf $D; mkdir -p $D; for f in "$PV"/*.npz; do ln -s "$f" $D/$(basename "$f"); done
export LOG=$W/logs/early_$TAG.log; : > "$LOG"
for i in 0 1 2; do bash cpu.sh 8 tools/stage2.py tpart $D $i 3 & done; wait
bash cpu.sh 2 tools/stage2.py tmerge $D 3
S2_PARAMS='{"n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}' bash cpu.sh 8 tools/stage2.py cv $D 5
TAU=$(/workspace/env/bin/python -I -c "import json; print(json.load(open('$D/s2_cv.json'))['best_tau'])")
if [ "${ENDS:-0}" = "1" ]; then bash cpu.sh 8 tools/stage2.py ends $D cands_s2.parquet s2 $TAU '[0.5,0.7,0.85,0.95]'; fi
echo "EARLY $TAG FINISHED $(date -u +%H:%M:%S)" >> "$LOG"
