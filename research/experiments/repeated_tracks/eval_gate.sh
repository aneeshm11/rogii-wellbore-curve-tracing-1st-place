#!/usr/bin/env bash
# 12-19: held-out evaluation of the gated single-copy table (7 flagged b12 wells), replicas into all copies, left trim 30.
set -uo pipefail
W=/workspace/rogii/work; cd $W; X=/workspace/scratch/dup; Z=/workspace/scratch/fs/s52a_1/mval/d; F=/workspace/scratch/fs/s64_fcpu/mtest/d
S='"repfix":true,"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000,"K":3.5,"wgam":1.0,"dec":{"max_jump":256.0,"max_gap":8}'
run() { # <tag> <mode> <trim> <side> <table>
  RF_MODE=$2 RF_TRIM=$3 RF_TRIMSIDE=$4 G1_FIX_PRED=$F G1_FIX_TABLE=$5 G1_ALT_MODES=rgb,rgba,pal,gray G1_ALT_PRED=$Z G1_ALT_TABLE=$Z/fused.parquet G1_ALT_COL=f SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 \
    LOG=$X/$1.log bash cpu.sh 8 /workspace/scratch/g1/variants_g1.py "[{\"tag\":\"$1\",$S}]"; }
run MG_all_t30left all 30 left $X/fixg_b12.parquet
/workspace/env/bin/python -I - > $X/eval_gate.txt 2>&1 <<'PY'
import pandas as pd
R = "/workspace/scratch/g1/res"
ids = ["f4227278", "f4c416cc", "f70f482a", "fabefbc5", "fdaad3d4", "fe08bedf", "fff8a87b"]
T = pd.DataFrame({t: pd.read_parquet(f"{R}/{t}.parquet").s[ids] for t in ("PM_K35", "RF_v4", "MC_all_t30left", "MG_all_t30left")})
print(T.round(4).to_string()); S = T.sum(); print("sum over the 7 wells:", S.round(3).to_dict())
a = pd.read_parquet(f"{R}/PM_K35.parquet").s; b = pd.read_parquet(f"{R}/MG_all_t30left.parquet").s
print("wells changed outside the flagged set:", int(((b - a).abs() > 1e-9).drop(ids).sum()), "| mean", round(float(b.mean()), 4), "vs", round(float(a.mean()), 4))
PY
echo "$(date -u +%H:%M:%S) EVAL GATE DONE" >> $X/eval_gate.txt
