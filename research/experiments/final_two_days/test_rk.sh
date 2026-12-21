#!/usr/bin/env bash
# test side of the ranker for a set of confidence sources:  bash test_rk.sh <feature dir name> <model dir name> <pred dir name> <member> [<member> ...]
set -uo pipefail
cd /workspace/rogii/work; X=/workspace/scratch/fx; D=/workspace/scratch/dup; ZT=/workspace/scratch/fs/s52a_1_t/mtest/d; FE=$1; MO=$2; PO=$3; shift 3
export ALT_TEST=1 ALT_SKIP=$D/wells_test_all.txt BT_ALT_MODES=rgb,rgba,pal,gray BT_ALT_PRED=$ZT BT_ALT_TABLE=$ZT/fusedf.parquet BT_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0
C=""; for m in "$@"; do [ -e $X/conf_${m}_t/DONE ] || { LOG=$X/conf_${m}_t.log bash cpu.sh 9 $X/conf_side.py runs/$m/pred_rtest $X/conf_${m}_t && touch $X/conf_${m}_t/DONE; grep -v -i warn $X/conf_${m}_t.log | tail -1 | cut -c1-200; }; C="$C,\"$X/conf_${m}_t\""; done
rm -f $X/${FE}_?.log; for i in 0 1 2 3; do LOG=$X/${FE}_$i.log bash cpu.sh 9 $X/rk_feat.py test $X/$FE $X/alt12_t "[${C:1}]" $i/4 & sleep 1; done; wait; grep -h "shard" $X/${FE}_?.log
for o in 0 1 2; do LOG=$X/${PO}_$o.log bash cpu.sh 9 $X/rk_pred.py $X/$FE $X/$MO/o$o $X/$PO/o$o & sleep 1; done; wait; grep -h -v -i warn $X/${PO}_?.log | tail -3
echo "$(date -u +%H:%M:%S) TEST SIDE $PO DONE"
