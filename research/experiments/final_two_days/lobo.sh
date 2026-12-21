#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; export MIN_PROB=0 SUB_NDIGITS=1
r() { LOG=$X/lobo_$1.log bash cpu.sh 8 $X/lobo.py "$@"; }
r base '{}' 800 1 & sleep 1.5; r t1600 '{"eta": 0.02}' 1600 1 & sleep 1.5; r seeds3 '{}' 800 3 & wait
r leaves63 '{"max_leaves": 63, "min_child_weight": 20}' 800 1 & sleep 1.5; r col15 '{"colsample_bytree": 0.15}' 1200 1 & sleep 1.5; r dart0 '{"subsample": 0.5, "reg_lambda": 30, "min_child_weight": 30}' 1000 1 & wait; echo "$(date -u +%H:%M:%S) LOBO DONE"
