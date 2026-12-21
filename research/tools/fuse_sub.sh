# CPU: late fusion of several pipelines -> held-out score for a set of weightings -> submission file for ONE of them.
# env: NAME; VALS and TESTS = space-separated "dump_dir|table.parquet|score column" (strongest pipeline first, same order);
#      RULES = json for the held-out comparison; RULE = json {"name": weights} used for the test file; TAU for the test file
#      (if TAU is empty the best held-out tau of RULE is used). MIN_PROBS = space-separated floors, one per pipeline (default 0.05).
cd /workspace/rogii/work; Z=/workspace/scratch/fs/$NAME; rm -rf $Z; mkdir -p $Z
export LOG=/workspace/rogii/work/logs/fs_$NAME.log; : > $LOG
say() { echo "$(date -u +%H:%M:%S) $*" >> $LOG; }
read -a MP <<< "${MIN_PROBS:-}"
resc() {  # <list> <prefix>
  i=0; L=""
  for item in $1; do
    IFS='|' read -r d t c <<< "$item"
    MIN_PROB=${MP[$i]:-0.05} bash cpu.sh 8 tools/rescore_dump.py $d $t $c $Z/$2_$i 0.02 &
    L="$L $Z/$2_$i"; i=$((i+1))
  done; wait; echo $L
}
LV=$(resc "$VALS" val); LT=$(resc "$TESTS" test)
n=$(echo $LV | wc -w); views=$(/workspace/env/bin/python -I -c "print([1]*$n)")
bash cpu.sh 8 tools/merge_dumps.py $Z/mval/d "{\"f_min\":0.6,\"views\":$views,\"rep\":\"first\"}" $LV &
bash cpu.sh 8 tools/merge_dumps.py $Z/mtest/d "{\"f_min\":0.6,\"views\":$views,\"rep\":\"first\"}" $LT & wait
bash cpu.sh 8 tools/fuse_eval.py $Z/mval/d "$RULES" ${TAUS:-0.3,0.35,0.4,0.45}
RN=$(/workspace/env/bin/python -I -c "import json,sys; print(list(json.loads(sys.argv[1]))[0])" "$RULE")
T=${TAU:-$(grep -F "[$RN]" $LOG | tail -1 | sed 's/.*best tau \([0-9.]*\).*/\1/')}
FUSE_WRITE=1 bash cpu.sh 8 tools/fuse_eval.py $Z/mtest/d "$RULE"
O=/workspace/rogii/subs/$NAME; mkdir -p $O
bash cpu.sh 8 tools/make_sub.py $Z/mtest/d $O/submission.csv.zip "{\"col\":\"f\",\"tau\":$T,\"table\":\"fused.parquet\"}"
say "FUSE_SUB $NAME FINISHED (rule $RN, tau $T) -> $O/submission.csv.zip"
