#!/usr/bin/env bash
# CPU: consensus merge of several first-stage models (held-out and test dumps), then tools/pipe_val.sh on the merged set.
# Environment: PN name; MV / MT space-separated held-out / test dump folders (strongest model first); MF floor on the
# members' class scores at merge time (merged scores are means, so no floor afterwards); ENDS as in pipe_val.sh
set -uo pipefail
W=/workspace/rogii/work; M=$W/runs/merged/$PN; mkdir -p $M; cd $W
n=$(echo $MV | wc -w); views=$(/workspace/env/bin/python -I -c "print([1]*$n)")
mrg() { tag=$1; shift; for d in "$@"; do until [ -e "$d/DONE" ]; do sleep 15; done; done
  LOG=$W/logs/pm_${PN}_$tag.log MIN_PROB=${MF:-0} bash cpu.sh 8 tools/merge_dumps.py $M/$tag "{\"f_min\":0.6,\"views\":$views}" "$@" && touch $M/$tag/DONE; }
: > logs/pm_${PN}_val.log; : > logs/pm_${PN}_test.log
mrg val $MV & mrg test $MT & wait
grep -h "wells, members" logs/pm_${PN}_val.log logs/pm_${PN}_test.log
SP=/workspace/scratch/j/pv_$$_$RANDOM.sh; cp tools/pipe_val.sh $SP
PN=$PN PV=$M/val PT=$M/test F="" MIN_PROB=0 bash $SP
