#!/usr/bin/env bash
cd /workspace/rogii/work; X=/workspace/scratch/fx; C=$X/pools/t2/cfg.json; export MIN_PROB=0 SUB_NDIGITS=1
for g in "0 1 2" "3 4"; do for k in $g; do LOG=$X/pools/t2_$k.log bash cpu.sh 8 $X/pool.py $C fold $k & sleep 1.5; done; wait; done
cp $X/pools/b2/*_test.parquet $X/pools/b2/pooled_0.ubj $X/pools/t2/; LOG=$X/pools/t2_second.log bash cpu.sh 8 $X/pool.py $C second; LOG=$X/pools/t2_write.log bash cpu.sh 4 $X/pool.py $C write; echo "$(date -u +%H:%M:%S) POOL T2 DONE"
