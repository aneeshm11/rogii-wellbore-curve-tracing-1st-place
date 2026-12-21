#!/usr/bin/env bash
# Where does d10u lose? Loss taxonomy (decomp2.py, j256 decode, no strokes) on b12 for the round-1 fusion s40_tfocus and for the same
# fusion with d10u for d10t (s50_d10u). Coverage misses growing = d10u learned the round-1 fusion's drops (the y chain would inherit
# them); spurious / calibration growing = drift of the second round.
set -uo pipefail
W=/workspace/rogii/work; cd $W; G=/workspace/scratch/g1; FS=/workspace/scratch/fs
say() { echo "$(date -u +%H:%M:%S) $*"; }
SP='{"tag":"tax","kind":"base","dec":{"max_jump":256.0,"max_gap":8}}'
for nm in s40_tfocus s50_d10u; do
  G1_PRED=$FS/$nm/mval/d G1_TABLE=$FS/$nm/mval/d/fused.parquet G1_COL=f G1_IDS=/workspace/scratch/plan/b12_ids.parquet G1_RES=$G/res_tax \
    SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$G/dc/tax_$nm.log bash cpu.sh 8 $G/decomp2.py "$SP" $G/dc/tax_$nm &
done
wait
for nm in s40_tfocus s50_d10u; do say "$nm: $(grep -h 'rew   pt\|plain pt' $G/dc/tax_$nm.log | tr '\n' ' ' | cut -c1-400)"; done
say "TAX D10U DONE"
