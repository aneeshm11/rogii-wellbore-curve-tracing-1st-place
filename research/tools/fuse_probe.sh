# CPU: late fusion of the reference pipeline (submission 6: merge c03_long + c04_st with its out-of-fold second-stage
# scores, already rescored in $Z/r2_val) with one or more other pipelines evaluated by tools/early_cv.sh / merge_cv.sh.
# env: NAME, PARTS (space-separated folders that hold cands_s2.parquet + the dump files), RULES (json for fuse_eval)
cd /workspace/rogii/work; Z=/workspace/scratch/fz
for d in $PARTS; do until [ -e $d/s2_perwell.parquet ]; do sleep 20; done; done
export LOG=/workspace/rogii/work/logs/fuse_$NAME.log; : > $LOG
i=0; L="$Z/r2_val"
for d in $PARTS; do i=$((i+1)); bash cpu.sh 8 tools/rescore_dump.py $d $d/cands_s2.parquet s2 $Z/${NAME}_p$i 0.02; L="$L $Z/${NAME}_p$i"; done
n=$(echo $L | wc -w); views=$(/workspace/env/bin/python -I -c "print([1]*$n)")
bash cpu.sh 8 tools/merge_dumps.py $Z/m_$NAME/d "{\"f_min\":0.6,\"views\":$views,\"rep\":\"first\"}" $L
bash cpu.sh 8 tools/fuse_eval.py $Z/m_$NAME/d "$RULES" ${TAUS:-0.3,0.35,0.4,0.45}
echo "FUSE $NAME FINISHED $(date -u +%H:%M:%S)" >> $LOG
