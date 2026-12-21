#!/usr/bin/env bash
# 12-19: keep GPU 2 busy: when both dumps of i02_s201 are done, start the second independent member (i03_s202: same recipe,
# new seed, dash augmentation 0.15). A HOLD_I03 file in this folder prevents the start.
set -uo pipefail
R=/workspace/rogii/work/runs; X=/workspace/scratch/gpu2; L=/workspace/launch.sh; TAG="gpu-host-2"
until [ -e $R/i02_s201/pred_fvall/DONE ] && [ -e $R/i02_s201/pred_ftest/DONE ]; do sleep 20; done
sleep 30
if [ -e $X/HOLD_I03 ]; then echo "$(date -u '+%H:%M:%S') HOLD_I03 present: i03 not started"; exit 0; fi
u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 2 | tr -d ' ')
echo "$(date -u '+%H:%M:%S') dumps done, GPU 2 at ${u} MiB -> submitting i03_s202"
nohup bash $L 2 "$TAG" $R/i03_s202/run.py > $X/qsub_i03.out 2>&1 &
sleep 90; tail -2 $R/i03_s202/train.log 2>/dev/null | cut -c1-200
echo "$(date -u '+%H:%M:%S') NEXT I03 DONE"
