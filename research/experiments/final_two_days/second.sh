#!/usr/bin/env bash
# second.sh <pool name> <fits at once>   second pass in parallel parts (first pass = folds + all must be there)
cd /workspace/rogii/work; X=/workspace/scratch/fx; N=$1; C=$X/pools/$N/cfg.json; J=${2:-3}; export MIN_PROB=0 SUB_NDIGITS=1; n=0
LOG=$X/pools/${N}_s_prep.log bash cpu.sh 6 $X/pool.py $C second prep || exit 1
for k in 0 1 2 3 4 all; do a="fold $k"; [ $k = all ] && a=all; LOG=$X/pools/${N}_s_$k.log bash cpu.sh 8 $X/pool.py $C second $a & sleep 1.2; n=$((n+1)); [ $((n % J)) -eq 0 ] && wait; done; wait
for m in s28s_d10tr53f s52s_d10xr53f s27s_d11h s28s_d12t s28s_g31t s28s_e22t; do LOG=$X/pools/${N}_s_$m.log bash cpu.sh 3 $X/pool.py $C second test $m & sleep 0.6; done; LOG=$X/pools/${N}_s_join.log bash cpu.sh 2 $X/pool.py $C second join & wait
LOG=$X/pools/${N}_write.log bash cpu.sh 4 $X/pool.py $C write; echo "$(date -u +%H:%M:%S) SECOND $N DONE"
