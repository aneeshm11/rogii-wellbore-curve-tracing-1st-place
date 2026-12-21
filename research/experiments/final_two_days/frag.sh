#!/usr/bin/env bash
cd /workspace/rogii/work; source /workspace/scratch/fx/s84env.sh
LOG=$X/frag.log bash cpu.sh 9 $X/frag.py $X/spec84.json $X/frag.parquet; echo "$(date -u +%H:%M:%S) FRAG DONE"
