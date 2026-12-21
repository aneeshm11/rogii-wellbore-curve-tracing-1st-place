#!/usr/bin/env bash
# Diagnostics on the yardstick (hf_r0 single pipeline, b12-fitted keep/drop): loss taxonomy on the 925 unseen-template wells
# and, like for like, on b12 (mostly familiar templates). j512 decode without strokes.
set -uo pipefail
W=/workspace/rogii/work; cd $W; G=/workspace/scratch/g1; M=$W/runs/merged/hf_r0v
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $G/res/yard_hf_r0.parquet ] && [ -e $G/res/yard_hf_r0_b12.parquet ]; do sleep 60; done
SP='{"tag":"ytax","kind":"base","dec":{"max_jump":512.0,"max_gap":8}}'
G1_PRED=$M/test G1_TABLE=$M/test/cands_s2.parquet G1_COL=s2 G1_IDS=/workspace/scratch/plan/hf925_ids.parquet G1_SOL=/workspace/scratch/plan/sol_hf925.parquet G1_RES=$G/res_hf \
  SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$G/dc/yard_tax_hf.log bash cpu.sh 8 $G/decomp2.py "$SP" $G/dc/yard_hf
say "unseen templates (925): $(grep -h 'rew   pt' $G/dc/yard_tax_hf.log | cut -c1-230)"
G1_PRED=$M/val G1_TABLE=$M/val/cands_s2.parquet G1_COL=s2 G1_IDS=/workspace/scratch/plan/b12_ids.parquet G1_RES=$G/res_hf \
  SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$G/dc/yard_tax_b12.log bash cpu.sh 8 $G/decomp2.py "$SP" $G/dc/yard_b12
say "b12 (same model): $(grep -h 'rew   pt' $G/dc/yard_tax_b12.log | cut -c1-230)"
say "YARD DIAG DONE"
