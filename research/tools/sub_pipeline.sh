#!/usr/bin/env bash
# CPU: dumps of one first-stage model -> second stage (held-out + training-well candidates, larger model) -> submission file.
#   PN=<name> PV=<val_dir> PT=<test_dir> PX=<train_dir> bash -s < tools/sub_pipeline.sh      (or the four as arguments)
# Tables are built as soon as each dump folder is complete (DONE file). Then the fit on everything (-> test scores) and
# the out-of-fold estimate (3 folds by well, gives the threshold) run side by side.
set -uo pipefail
N=${1:-$PN}; V=$(readlink -f "${2:-$PV}"); T=$(readlink -f "${3:-$PT}"); X=$(readlink -f "${4:-$PX}")
W=/workspace/rogii/work; S=/workspace/rogii/subs/$N; mkdir -p "$S"
BIG='{"n_estimators": 1500, "num_leaves": 63, "min_child_samples": 80}'
cd $W
tbl() {   # candidate table of one dump folder, built by three processes side by side
  until [ -e "$1/DONE" ]; do sleep 20; done
  for i in 0 1 2; do LOG=$W/logs/pipe_${N}_tbl_$2_p$i.log bash cpu.sh 8 tools/stage2.py tpart "$1" $i 3 & done; wait
  LOG=$W/logs/pipe_${N}_tbl_$2.log bash cpu.sh 2 tools/stage2.py tmerge "$1" 3
}
: > logs/pipe_${N}_tbl_v.log; : > logs/pipe_${N}_tbl_t.log; : > logs/pipe_${N}_tbl_x.log
tbl "$V" v & tbl "$T" t & tbl "$X" x & wait
: > logs/pipe_$N.log; : > logs/pipe_${N}_cv.log
( LOG=$W/logs/pipe_$N.log bash cpu.sh 8 tools/stage2.py fit "$V" "$S/stage2.txt" "$X" "$BIG"; LOG=$W/logs/pipe_$N.log bash cpu.sh 8 tools/stage2.py apply "$T" "$S/stage2.txt" ) &
( LOG=$W/logs/pipe_${N}_cv.log bash cpu.sh 8 tools/stage2.py cvx "$V" "$X" 3 "[[\"big+train\", 1.0, $BIG]]" ) &
wait
TAU=$(/workspace/env/bin/python -I -c "import json; print(json.load(open('$V/sx_cv.json'))['big+train']['tau'])")
TE=""
if [ "${ENDS:-0}" = "1" ]; then      # models with an end-point head: cut kept candidates at predicted annotation ends if that pays out-of-fold
  LOG=$W/logs/pipe_${N}_cv.log bash cpu.sh 8 tools/stage2.py ends "$V" cands_sx.parquet "s_big+train" $TAU '[0.3,0.5,0.7]'
  TE=$(/workspace/env/bin/python -I -c "import json; d=json.load(open('$V/ends_cv.json')); print('' if d['best_tau_end'] is None else d['best_tau_end'])")
fi
if [ -n "$TE" ]; then
  LOG=$W/logs/pipe_$N.log bash cpu.sh 8 tools/make_sub.py "$T" "$S/s2/submission.csv.zip" "{\"col\":\"s2\",\"tau\":$TAU,\"tau_end\":$TE}"
else
  LOG=$W/logs/pipe_$N.log bash cpu.sh 8 tools/make_sub.py "$T" "$S/s2/submission.csv.zip" "{\"col\":\"s2\",\"tau\":$TAU}"
fi
grep -h -v -i warn $W/logs/pipe_${N}_cv.log $W/logs/pipe_$N.log | grep -E "^\[|held-out|fitted|scored|submission|ok|ERR|rror" | cut -c1-260
echo "PIPELINE $N FINISHED $(date -u +%H:%M:%S)"
