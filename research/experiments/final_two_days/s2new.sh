#!/usr/bin/env bash
# bash s2new.sh <output table name> <extra dirs, comma-separated>    out-of-fold keep/drop scores of the six adapted members with further unseen wells in the training
cd /workspace/rogii/work
X=/workspace/scratch/fx; R=runs/merged
export MIN_PROB=0 SUB_NDIGITS=1 S2_PARAMS='{"n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}' S2_EXTRA=$2 S2_BADW=$X/misplaced.txt S2_OUT=$1
n=0
for m in s28s_d10t s52s_d10x s27s_d11h s28s_d12t s28s_g31t s28s_e22t; do
  LOG=$X/s2new_$1_$m.log bash cpu.sh 8 tools/stage2.py cv $R/$m/val 5 &
  n=$((n+1)); [ $((n % 3)) -eq 0 ] && wait
done
wait
for m in s28s_d10t s52s_d10x s27s_d11h s28s_d12t s28s_g31t s28s_e22t; do echo "$m $(grep -h AUC $X/s2new_$1_$m.log | tail -1 | cut -c1-170)"; done
echo "$(date -u +%H:%M:%S) S2NEW $1 DONE"
