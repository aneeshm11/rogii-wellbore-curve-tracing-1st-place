#!/usr/bin/env bash
# CPU: one first-stage model (or one merged set) -> second stage fitted on the held-out wells only -> submission file.
# Run through tools/runsh.sh (a private copy, as a script file). Environment:
#   PN  name            PV  held-out dump folder      PT  test dump folder
#   F   optional floor on the class score (the dumps are then read through symlinked views with MIN_PROB=F)
#   ENDS=1  also evaluate cutting kept candidates at predicted annotation ends (models with the end-point head)
# Why held-out only: the long-trained first stage scores its training wells better than unseen ones, so candidates of
# training wells teach the second stage to trust the class score too much (measured: 0.8913 with them, 0.8926 without).
set -uo pipefail
W=/workspace/rogii/work; S=/workspace/rogii/subs/$PN; mkdir -p "$S"; cd $W
P8='{"n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}'
if [ -n "${F:-}" ]; then D=$W/runs/floor/$PN; mkdir -p $D; V=$D/val; T=$D/test; export MIN_PROB=$F; else V=$PV; T=$PT; fi
prep() {   # source folder, tag: wait for the dump, make the floor view if asked, build the candidate table with 3 processes
  until [ -e "$1/DONE" ]; do sleep 15; done
  if [ -n "${F:-}" ]; then mkdir -p $D/$2; for f in "$1"/*.npz; do ln -sf "$f" $D/$2/$(basename "$f"); done; touch $D/$2/DONE; X=$D/$2; else X=$1; fi
  for i in 0 1 2; do LOG=$W/logs/pv_${PN}_tbl_$2_p$i.log bash cpu.sh 8 tools/stage2.py tpart "$X" $i 3 & done; wait
  LOG=$W/logs/pv_${PN}_tbl_$2.log bash cpu.sh 2 tools/stage2.py tmerge "$X" 3
}
: > logs/pv_${PN}_tbl_val.log; : > logs/pv_${PN}_tbl_test.log; : > logs/pv_$PN.log; : > logs/pv_${PN}_cv.log
prep "$PV" val & prep "$PT" test & wait
( S2_PARAMS="$P8" LOG=$W/logs/pv_${PN}_cv.log bash cpu.sh 8 tools/stage2.py cv "$V" 5 ) &
( LOG=$W/logs/pv_$PN.log bash cpu.sh 8 tools/stage2.py fit "$V" "$S/stage2.txt" - "$P8"; LOG=$W/logs/pv_$PN.log bash cpu.sh 8 tools/stage2.py apply "$T" "$S/stage2.txt" ) &
wait
TAU=$(/workspace/env/bin/python -I -c "import json; print(json.load(open('$V/s2_cv.json'))['best_tau'])")
TE=""
if [ "${ENDS:-0}" = "1" ]; then
  LOG=$W/logs/pv_${PN}_cv.log bash cpu.sh 8 tools/stage2.py ends "$V" cands_s2.parquet s2 $TAU '[0.5,0.7,0.85,0.95]'
  TE=$(/workspace/env/bin/python -I -c "import json; d=json.load(open('$V/ends_cv.json')); print('' if d['best_tau_end'] is None else d['best_tau_end'])")
fi
if [ -n "$TE" ]; then KW="{\"col\":\"s2\",\"tau\":$TAU,\"tau_end\":$TE}"; else KW="{\"col\":\"s2\",\"tau\":$TAU}"; fi
LOG=$W/logs/pv_$PN.log bash cpu.sh 8 tools/make_sub.py "$T" "$S/s2/submission.csv.zip" "$KW"
echo "== $PN | threshold $TAU | end cut '${TE}'"
grep -h -v -i warn $W/logs/pv_${PN}_cv.log | grep -E "^BEST|^\[tau_end|^\[prob tau=0.6|rror|Trace" | cut -c1-230
grep -h -v -i warn $W/logs/pv_$PN.log | grep -E "fitted|scored|ok|submission|ERR|rror|Trace" | cut -c1-230
echo "PIPELINE $PN FINISHED $(date -u +%H:%M:%S)"
