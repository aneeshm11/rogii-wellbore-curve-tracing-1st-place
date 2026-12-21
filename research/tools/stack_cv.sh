# CPU: learned stacking on a late-fusion merge (members = pipelines rescored with their out-of-fold second-stage scores):
# candidate table on the merged clusters -> a 5-fold second stage whose inputs include every member's score.
# env: D (merged dir with the cluster dumps), TAG
cd /workspace/rogii/work
export LOG=/workspace/rogii/work/logs/stack_$TAG.log; : > "$LOG"
export MIN_PROB=0
for i in 0 1 2; do bash cpu.sh 8 tools/stage2.py tpart $D $i 3 & done; wait
bash cpu.sh 2 tools/stage2.py tmerge $D 3
S2_PARAMS='{"n_estimators": 400, "num_leaves": 15, "min_child_samples": 80}' bash cpu.sh 8 tools/stage2.py cv $D 5
echo "STACK $TAG FINISHED $(date -u +%H:%M:%S)" >> "$LOG"
