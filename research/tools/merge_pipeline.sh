#!/usr/bin/env bash
# CPU: two first-stage models -> consensus-merged candidates -> second stage -> submission file.
#   bash tools/merge_pipeline.sh <name> <A_val> <A_test> <A_train> <B_val> <B_test> <B_train>
# A is the stronger model (its zone profile and context rows are kept). Waits for A's dump folders to be complete.
set -uo pipefail
# arguments may also come from the environment (PN, A1..A3, B1..B3): PN=.. bash -s < tools/merge_pipeline.sh
if [ $# -eq 0 ]; then set -- "$PN" "$A1" "$A2" "$A3" "$B1" "$B2" "$B3"; fi
N=$1; W=/workspace/rogii/work; M=$W/runs/merged/$N; mkdir -p $M
cd $W
mrg() {  # tag, A dir, B dir
  until [ -e "$2/DONE" ]; do sleep 20; done
  LOG=$W/logs/merge_${N}_$1.log bash cpu.sh 8 tools/merge_dumps.py $M/$1 '{"f_min":0.6,"views":[1,1]}' "$2" "$3" && touch $M/$1/DONE
}
: > logs/merge_${N}_val.log; : > logs/merge_${N}_test.log; : > logs/merge_${N}_tr.log
mrg val "$2" "$5" & mrg test "$3" "$6" & mrg tr "$4" "$7" & wait
grep -h "wells, members" logs/merge_${N}_val.log logs/merge_${N}_test.log logs/merge_${N}_tr.log
PN=$N PV=$M/val PT=$M/test PX=$M/tr bash "$(SP=/workspace/scratch/j/sp_$$_$RANDOM.sh; cp tools/sub_pipeline.sh $SP; echo $SP)"
