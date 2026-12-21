# CPU: submission from the all-data member c09_all merged with c03_long, built EXACTLY like submission 6 (production merge
# options, candidate table under the old decoder, the production second stage fitted on the held-out merge, new decoder
# for the curves): the only change against submission 6 is the member c04_st -> c09_all.
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; PN=s08_c03_c09all; M=$R/merged/$PN; mkdir -p $M /workspace/rogii/subs/$PN
until [ -e $R/c09_all/pred_ftest/DONE ]; do sleep 15; done
: > logs/pm_${PN}_test.log; : > logs/pv_$PN.log
LOG=$W/logs/pm_${PN}_test.log MIN_PROB=0.05 bash cpu.sh 8 tools/merge_dumps.py $M/test '{"f_min":0.6,"views":[1,1]}' $R/c03_long/pred_ftest $R/c09_all/pred_ftest && touch $M/test/DONE
grep -h "wells, members" logs/pm_${PN}_test.log
export MIN_PROB=0
for i in 0 1 2; do DEC_JSON='{"wide":4.0}' LOG=$W/logs/pv_${PN}_tbl_p$i.log bash cpu.sh 8 tools/stage2.py tpart $M/test $i 3 & done; wait
DEC_JSON='{"wide":4.0}' LOG=$W/logs/pv_${PN}_tbl.log bash cpu.sh 2 tools/stage2.py tmerge $M/test 3
DEC_JSON='{"wide":4.0}' LOG=$W/logs/pv_$PN.log bash cpu.sh 8 tools/stage2.py apply $M/test /workspace/rogii/subs/s06m2_c03_c04/stage2.txt
LOG=$W/logs/pv_$PN.log bash cpu.sh 8 tools/make_sub.py $M/test /workspace/rogii/subs/$PN/submission.csv.zip '{"col":"s2","tau":0.35}'
grep -h -v -i warn $W/logs/pv_$PN.log | grep -E "scored|ok|submission|ERR|rror|Trace" | cut -c1-230
echo "PIPELINE $PN FINISHED $(date -u +%H:%M:%S)"
