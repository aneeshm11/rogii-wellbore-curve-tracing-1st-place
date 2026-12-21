#!/usr/bin/env bash
# dumps + single pipeline of one independent member:  bash member_chain.sh <run> <pipeline name> [checkpoint]
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg; X=/workspace/scratch/gpu2
L=/workspace/launch.sh; TAG="gpu-host-2"; E=$1; PN=$2; PY=/workspace/env/bin/python
say() { echo "$(date -u +%H:%M:%S) [$E] $*"; }
CK=${3:-$(ls -1 $R/$E/ema_*.pt | tail -1)}
say "checkpoint $CK"
for t in fvall ftest; do
  if [ ! -e $R/$E/pred_$t/DONE ]; then
    wells=test; [ $t = fvall ] && wells=val_all
    $PY tools/mkrun.py predict $E $t "{\"ckpt\": \"$CK\", \"wells\": \"$wells\", \"px_budget\": 11501568, \"cores\": 8, \"threads\": 3, \"need_gpu_gb\": 30, \"keep_p\": 0.05}" > /dev/null
    nohup bash $L 2 "$TAG" $R/$E/pred_$t.py > $X/qsub_${E}_$t.out 2>&1 &
    say "dump $t submitted"; sleep 30
  fi
done
until [ -e $R/$E/pred_fvall/DONE ] && [ -e $R/$E/pred_ftest/DONE ]; do sleep 20; done; say "dumps done"
touch $X/DUMPS_DONE_$E
PN=$PN MEMBERS="$E" bash $K/pipe_genN.sh > $W/logs/pipe_${PN}_full.log 2>&1
say "single pipeline $PN: $(grep -h 'held-out CV' $W/logs/pipe_${PN}_full.log | tail -1 | cut -c1-170)"
say "MEMBER CHAIN $E DONE"
