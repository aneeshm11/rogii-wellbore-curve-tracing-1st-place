#!/usr/bin/env bash
# Missed-curve coverage diagnostic on the 925 unseen-template wells and on b12 with the yardstick model (hf_r0)
set -uo pipefail
W=/workspace/rogii/work; cd $W; G=/workspace/scratch/g1; M=$W/runs/merged/hf_r0v
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $G/res/yard_hf_r0.parquet ] && [ -e $G/res/yard_hf_r0_b12.parquet ] && grep -q "YARD DIAG DONE" $G/yard_diag.out 2>/dev/null; do sleep 60; done
G1_PRED=$M/test G1_TABLE=$M/test/cands_s2.parquet G1_COL=s2 G1_IDS=/workspace/scratch/plan/hf925_ids.parquet G1_SOL=/workspace/scratch/plan/sol_hf925.parquet G1_RES=$G/res_hf \
  SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$G/dc/misscov_yard_hf.log bash cpu.sh 8 $G/miss_cov.py $G/dc/yard_hf
G1_PRED=$M/val G1_TABLE=$M/val/cands_s2.parquet G1_COL=s2 G1_IDS=/workspace/scratch/plan/b12_ids.parquet G1_RES=$G/res_hf \
  SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$G/dc/misscov_yard_b12.log bash cpu.sh 8 $G/miss_cov.py $G/dc/yard_b12
say "YARD DIAG2 DONE"
