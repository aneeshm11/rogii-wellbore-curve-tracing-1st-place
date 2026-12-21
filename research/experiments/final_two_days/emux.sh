#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export MIN_PROB=0 SUB_NDIGITS=1
until [ -e runs/merged/x06/new/cands.parquet ]; do sleep 4; done; sleep 4; nohup bash /workspace/launch.sh 2 "gpu-host-2" /workspace/rogii/work/runs/gbst/emux.py > /workspace/scratch/gpu2/qsub_emux.out 2>&1 &
until [ -e $X/emux/x06.parquet ] && grep -q "x06 mix75" $X/emux.log; do sleep 4; done; for c in own mix75; do LOG=$X/emuxsc_x06_$c.log bash cpu.sh 8 $X/emuxsc.py x06 $c & sleep 2; done; wait
until [ -e $X/emux/x09.parquet ] && grep -q "EMUX DONE" $X/emux.log; do sleep 4; done; for c in own mix75; do LOG=$X/emuxsc_x09_$c.log bash cpu.sh 8 $X/emuxsc.py x09 $c & sleep 2; done; wait; echo "$(date -u +%H:%M:%S) EMUX SCORES DONE"
