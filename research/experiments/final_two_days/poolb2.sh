#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; C=$X/pools/b2/cfg.json; export MIN_PROB=0 SUB_NDIGITS=1
for k in 2 3 4; do LOG=$X/pools/b2_$k.log bash cpu.sh 8 $X/pool.py $C fold $k & sleep 1.5; done; LOG=$X/pools/b2_all.log bash cpu.sh 8 $X/pool.py $C all & wait; LOG=$X/pools/b2_write.log bash cpu.sh 4 $X/pool.py $C write; echo "$(date -u +%H:%M:%S) POOL B2 DONE $(ls $X/pools/b2/*.parquet | wc -l) tables"
