# CPU: two first-stage models -> consensus merge -> candidate tables -> keep/drop stage (held-out CV + final fit) -> test scores
# -> submission file. The production recipe of submission 9, parameterised.
# env: PN (name), A (stronger model's run), B (second run), TAGV / TAGT (dump tags, default fvall / ftest), ONLYVAL=1 to stop after the held-out CV
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; M=$R/merged/$PN; S=/workspace/rogii/subs/$PN; mkdir -p $M $S
TV=${TAGV:-fvall}; TT=${TAGT:-ftest}; P2='{"n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}'; OLD='{"wide":4.0,"sx":0,"sy":0}'
say() { echo "$(date -u +%H:%M:%S) $*"; }
side() {  # merge + table for one side: <val|test> <tag>
  until [ -e $R/$A/pred_$2/DONE ] && [ -e $R/$B/pred_$2/DONE ]; do sleep 20; done
  if [ ! -e $M/$1/DONE ]; then
    LOG=$W/logs/pg_${PN}_m$1.log MIN_PROB=0.05 bash cpu.sh 8 tools/merge_dumps.py $M/$1 '{"f_min":0.6,"views":[1,1]}' $R/$A/pred_$2 $R/$B/pred_$2 && touch $M/$1/DONE
  fi
  say "$1 merged: $(grep -h 'wells, members' $W/logs/pg_${PN}_m$1.log | tail -1 | cut -c1-160)"
  if [ ! -e $M/$1/cands.parquet ]; then
    for i in 0 1 2; do MIN_PROB=0 DEC_JSON="$OLD" LOG=$W/logs/pg_${PN}_t$1_p$i.log bash cpu.sh 8 tools/stage2.py tpart $M/$1 $i 3 & done; wait
    MIN_PROB=0 DEC_JSON="$OLD" LOG=$W/logs/pg_${PN}_t$1.log bash cpu.sh 2 tools/stage2.py tmerge $M/$1 3
  fi
  say "$1 table: $(grep -h -v -i warn $W/logs/pg_${PN}_t$1.log | tail -1 | cut -c1-160)"
}
: > logs/pg_${PN}_cv.log; : > logs/pg_${PN}_fit.log
side val $TV
( MIN_PROB=0 SUB_NDIGITS=1 S2_PARAMS="$P2" LOG=$W/logs/pg_${PN}_cv.log bash cpu.sh 8 tools/stage2.py cv $M/val 5; say "held-out CV: $(grep -h '^BEST' $W/logs/pg_${PN}_cv.log | cut -c1-200)"; grep -h "tau=0.35\]" $W/logs/pg_${PN}_cv.log | cut -c1-160 ) &
if [ "${ONLYVAL:-0}" = "1" ]; then wait; say "PIPE $PN VAL FINISHED"; exit 0; fi
side test $TT
MIN_PROB=0 LOG=$W/logs/pg_${PN}_fit.log bash cpu.sh 8 tools/stage2.py fit $M/val $S/stage2.txt - "$P2"
MIN_PROB=0 DEC_JSON="$OLD" LOG=$W/logs/pg_${PN}_fit.log bash cpu.sh 8 tools/stage2.py apply $M/test $S/stage2.txt
wait
SUB_NDIGITS=1 LOG=$W/logs/pg_${PN}_fit.log bash cpu.sh 8 tools/make_sub.py $M/test $S/submission.csv.zip '{"col":"s2","tau":0.35}'
grep -h -v -i warn $W/logs/pg_${PN}_fit.log | grep -E "fitted|scored|submission|ok|ERR|rror|Trace" | cut -c1-230
say "PIPE $PN FINISHED"
