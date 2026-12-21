#!/usr/bin/env bash
# 12-19: single-copy inference of the 31 repeated-track wells with the six test-adapted members, on GPU 2 right after the
# i02 training ends (small batches, one job at a time, next to the i02 dumps).
set -uo pipefail
R=/workspace/rogii/work/runs; X=/workspace/scratch/dup; L=/workspace/launch.sh; TAG="gpu-host-2"
until grep -q "=== done at step" $R/i02_s201/train.log 2>/dev/null; do sleep 20; done
sleep 75
for m in d10t d10x d11h d12t g31t e22t; do
  if [ ! -e $R/$m/pred_fmask/DONE ]; then
    nohup bash $L 2 "$TAG" $R/$m/pred_fmask.py > $X/qsub_mask_$m.out 2>&1 &
    echo "$(date -u '+%H:%M:%S') submitted mask dump $m"
    until [ -e $R/$m/pred_fmask/DONE ]; do sleep 10; if grep -qE "EXCEPTION|Traceback|NOT OK" $R/$m/pred_fmask/predict.log 2>/dev/null; then echo "$(date -u '+%H:%M:%S') FAILED $m: $(tail -2 $R/$m/pred_fmask/predict.log | cut -c1-200)"; break; fi; done
    echo "$(date -u '+%H:%M:%S') $m: $(tail -1 $R/$m/pred_fmask/predict.log 2>/dev/null | cut -c1-120)"
  fi
done
echo "$(date -u '+%H:%M:%S') MASK DUMPS DONE"
