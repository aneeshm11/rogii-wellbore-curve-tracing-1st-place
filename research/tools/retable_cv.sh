# CPU: rebuild the candidate table of a dump under the current decoder defaults (registration shift, float coordinates)
# in a symlinked view and run the 5-fold second stage.  env: PV (dump dir), TAG
set -uo pipefail
W=/workspace/rogii/work; cd $W; D=/workspace/scratch/rt_$TAG
rm -rf $D; mkdir -p $D; for f in "$PV"/*.npz; do ln -s "$f" $D/$(basename "$f"); done
export LOG=$W/logs/rt_$TAG.log; : > "$LOG"; export SUB_NDIGITS=1 MIN_PROB=0
for i in 0 1 2; do bash cpu.sh 8 tools/stage2.py tpart $D $i 3 & done; wait
bash cpu.sh 2 tools/stage2.py tmerge $D 3
S2_PARAMS='{"n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}' bash cpu.sh 8 tools/stage2.py cv $D 5
echo "RETABLE $TAG FINISHED $(date -u +%H:%M:%S)" >> "$LOG"
