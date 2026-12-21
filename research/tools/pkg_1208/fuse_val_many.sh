# CPU, held-out only: one merge of many rescored pipelines, several fixed weightings.
# env: NAME, MF = member file (name|val_dir|val_table|val_col|min_prob), RULES = json {"rule":[w...]}, TAUS (default 0.35)
set -uo pipefail
cd /workspace/rogii/work; W=/workspace/rogii/work; Z=/workspace/scratch/fs/$NAME; rm -rf $Z; mkdir -p $Z
export LOG=$W/logs/fs_$NAME.log; : > $LOG; export SUB_NDIGITS=1 FAM_SET=all
mapfile -t L < <(grep -v '^#' $MF | grep '|'); n=${#L[@]}; VIEWS=$(/workspace/env/bin/python -I -c "print([1]*$n)")
i=0; D=""
for l in "${L[@]}"; do
  IFS='|' read -r nm d t c mp <<< "$l"
  [ -e $t ] || { echo "MISSING $t" >> $LOG; exit 1; }
  MIN_PROB=$mp bash cpu.sh 8 tools/rescore_dump.py $d $t $c $Z/val_$i 0.02 &
  D="$D $Z/val_$i"; i=$((i+1)); [ $((i % 3)) -eq 0 ] && wait
done; wait
bash cpu.sh 8 tools/merge_dumps.py $Z/mval/d "{\"f_min\":0.6,\"views\":$VIEWS,\"rep\":\"first\"}" $D
bash cpu.sh 8 tools/fuse_eval.py $Z/mval/d "$RULES" ${TAUS:-0.35}
echo "MANY $NAME DONE" >> $LOG
