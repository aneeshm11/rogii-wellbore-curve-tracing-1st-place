#!/usr/bin/env bash
# x03's predictions of the 568 test-like wells (and the ordinary ones that are there) -> candidate table -> replay test and pooled model of version C
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; X=/workspace/scratch/fx; M=$R/merged/x03/new; OLD='{"wide":4.0,"sx":0,"sy":0}'; say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $R/x03_s303/pred_fx0/DONE ] && [ -e $R/x03_s303/pred_fx1/DONE ]; do sleep 2; done; mkdir -p $R/x03_s303/pred_fx $M
for h in 0 1; do for f in $R/x03_s303/pred_fx$h/*.npz; do ln -sf $f $R/x03_s303/pred_fx/; done; done; say "dumps linked: $(ls $R/x03_s303/pred_fx/*.npz | wc -l) wells"
LOG=$X/x03_m.log MIN_PROB=0.05 bash cpu.sh 9 tools/merge_dumps.py $M '{"f_min":0.6,"views":[1]}' $R/x03_s303/pred_fx; say merged
for i in 0 1 2; do MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x03_t$i.log bash cpu.sh 9 tools/stage2.py tpart $M $i 3 & done; wait; MIN_PROB=0 DEC_JSON="$OLD" LOG=$X/x03_t.log bash cpu.sh 2 tools/stage2.py tmerge $M 3; touch $M/DONE; say "X03 TABLE DONE"
export MIN_PROB=0 SUB_NDIGITS=1; C=$X/pools/c/cfg.json
for m in x09 x06; do LOG=$X/emuc_${m}_with.log bash cpu.sh 8 $X/emuc.py $m with 1600 0.02 & sleep 1.2; done
for k in 0 1 2 3 4 all; do a="fold $k"; [ $k = all ] && a=all; LOG=$X/pools/c_$k.log bash cpu.sh 8 $X/pool.py $C $a & sleep 1.2; done; wait
LOG=$X/pools/c_write.log bash cpu.sh 4 $X/pool.py $C write; say "POOL C DONE $(ls $X/pools/c/*.parquet | wc -l) tables"; cat $X/emuc_*.log | grep -v -i warn
