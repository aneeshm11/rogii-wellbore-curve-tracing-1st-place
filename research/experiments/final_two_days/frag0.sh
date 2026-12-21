#!/usr/bin/env bash
cd /workspace/rogii/work; source /workspace/scratch/fx/s84env.sh
LOG=$X/frag0.log bash cpu.sh 9 $X/frag0.py $X/spec84.json $X/frag0.parquet; echo "$(date -u +%H:%M:%S) FRAG0 DONE"
