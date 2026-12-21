#!/usr/bin/env bash
# bash cvx_run.sh <name> <judged frame> <extra frame>    keep/drop model with and without further wells, judged out of fold on the first frame
cd /workspace/rogii/work
X=/workspace/scratch/fx
export MIN_PROB=0 LOG=$X/cvx_$1.log
export DEC_JSON='{"wide":4.0,"sx":0,"sy":0}'
bash cpu.sh 9 tools/stage2.py cvx "$2" "$3" 5 "$(cat $X/cvx_variants.json)"
echo "$(date -u +%H:%M:%S) CVX $1 DONE"
