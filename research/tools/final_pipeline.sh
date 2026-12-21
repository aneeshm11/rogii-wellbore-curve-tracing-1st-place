# CPU: last submission of the day - consensus merge of up to four first-stage models, second stage on merged candidates.
# Environment: PN (name), MEM (space-separated member tags: each "<run>:<prefix>", e.g. "c03_long:f c02_st:f c01_r3:f a01r_s1024:e12")
# For a member "<run>:<p>" the dumps are runs/<run>/pred_<p>vall, pred_<p>test, pred_<p>tr (all must have a DONE file).
set -uo pipefail
W=/workspace/rogii/work; R=$W/runs; M=$R/merged/$PN; mkdir -p $M; cd $W
V=""; T=""; X=""; n=0
for m in $MEM; do run=${m%%:*}; p=${m##*:}; V="$V $R/$run/pred_${p}vall"; T="$T $R/$run/pred_${p}test"; X="$X $R/$run/pred_${p}tr"; n=$((n+1)); done
views=$(/workspace/env/bin/python -I -c "print([1]*$n)")
mrg() {  # tag, dirs...
  tag=$1; shift
  for d in "$@"; do until [ -e "$d/DONE" ]; do sleep 15; done; done
  LOG=$W/logs/merge_${PN}_$tag.log MIN_PROB=${MF:-0} bash cpu.sh 8 tools/merge_dumps.py $M/$tag "{\"f_min\":0.6,\"views\":$views}" "$@" && touch $M/$tag/DONE
}
: > logs/merge_${PN}_val.log; : > logs/merge_${PN}_test.log; : > logs/merge_${PN}_tr.log
mrg val $V & mrg test $T & mrg tr $X & wait
grep -h "wells, members" logs/merge_${PN}_val.log logs/merge_${PN}_test.log logs/merge_${PN}_tr.log
PN=$PN PV=$M/val PT=$M/test PX=$M/tr MIN_PROB=0 bash "$(SP=/workspace/scratch/j/sp_$$_$RANDOM.sh; cp tools/sub_pipeline.sh $SP; echo $SP)"
