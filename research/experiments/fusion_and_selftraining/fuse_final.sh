# CPU: late fusion of pipelines -> held-out check of ONE fixed rule (plus the first member alone) -> fused test table -> submission file.
# env: NAME, MF = file with one member per line: name|val_dir|val_table|val_col|test_dir|test_table|test_col|weight  (first = geometry)
#      TAU (default 0.35), ONLYVAL=1 to stop after the held-out check, SKIPVAL=1 to skip it. All dumps are merged dumps (floor 0).
set -uo pipefail
cd /workspace/rogii/work; W=/workspace/rogii/work; Z=/workspace/scratch/fs/$NAME; rm -rf $Z; mkdir -p $Z
export LOG=$W/logs/fs_$NAME.log; : > $LOG; export SUB_NDIGITS=1 FAM_SET=all
T=${TAU:-0.35}; say() { echo "$(date -u +%H:%M:%S) $*"; }
mapfile -t L < <(grep -v '^#' $MF | grep '|'); n=${#L[@]}
WTS=$(for l in "${L[@]}"; do echo "$l" | cut -d'|' -f8; done | paste -sd, -); ONE=$(/workspace/env/bin/python -I -c "print(','.join(['1'] + ['0'] * ($n - 1)))")
VIEWS=$(/workspace/env/bin/python -I -c "print([1]*$n)")
say "$NAME: $n members, weights [$WTS], tau $T: $(for l in "${L[@]}"; do echo -n "$(echo "$l" | cut -d'|' -f1) "; done)"
resc() {  # <val|test> : rescored copies, three at a time
  i=0; D=""
  for l in "${L[@]}"; do
    IFS='|' read -r nm vd vt vc td tt tc wt <<< "$l"
    if [ "$1" = "val" ]; then d=$vd; t=$vt; c=$vc; else d=$td; t=$tt; c=$tc; fi
    [ -e $d/$t ] || { say "MISSING $d/$t"; exit 1; }
    MIN_PROB=0 bash cpu.sh 8 tools/rescore_dump.py $d $d/$t $c $Z/$1_$i 0.02 &
    D="$D $Z/$1_$i"; i=$((i+1)); [ $((i % 3)) -eq 0 ] && wait
  done; wait
  bash cpu.sh 8 tools/merge_dumps.py $Z/m$1/d "{\"f_min\":0.6,\"views\":$VIEWS,\"rep\":\"first\"}" $D
  say "$1 merged: $(grep -h 'wells, members' $LOG | tail -1 | cut -c1-150)"
}
if [ "${SKIPVAL:-0}" != "1" ]; then
  resc val
  bash cpu.sh 8 tools/fuse_eval.py $Z/mval/d "{\"first\":[$ONE],\"fused\":[$WTS]}" $T
  grep -h -E "^\[" $LOG | cut -c1-220
fi
if [ "${ONLYVAL:-0}" = "1" ]; then say "FUSE $NAME VAL FINISHED"; exit 0; fi
resc test
FUSE_WRITE=1 bash cpu.sh 8 tools/fuse_eval.py $Z/mtest/d "{\"fused\":[$WTS]}"
O=/workspace/rogii/subs/$NAME; mkdir -p $O
TB=fused.parquet
if [ "${FILL:-1}" = "1" ]; then   # risk-free fill: a window without any kept candidate emits its top candidate
  CUDA_VISIBLE_DEVICES="" taskset -c 40-43 /workspace/env/bin/python /workspace/scratch/pkg/fill_table.py $Z/mtest/d/fused.parquet $Z/mtest/d/fusedf.parquet f $T 0.05 >> $LOG 2>&1; TB=fusedf.parquet
fi
bash cpu.sh 8 tools/make_sub.py $Z/mtest/d $O/submission.csv.zip "{\"col\":\"f\",\"tau\":$T,\"table\":\"$TB\"}"
grep -h -v -i warn $LOG | grep -E "fused table|filled|submission|ok|ERR|rror|Trace" | tail -6 | cut -c1-230
say "FUSE $NAME FINISHED -> $O/submission.csv.zip"
