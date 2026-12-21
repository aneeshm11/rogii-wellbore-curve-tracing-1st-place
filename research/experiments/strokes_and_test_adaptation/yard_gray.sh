#!/usr/bin/env bash
# Re-check the gray-track choices on the 925 held-out-family wells (yardstick hf_r0 single pipeline, its b12-fitted keep/drop):
# base decode, s31-like K3 j256, s32 (weight-aware K3.8 j256), s33 (weight-aware K3.7 j512), j1000 - all paired per well.
set -uo pipefail
W=/workspace/rogii/work; cd $W; G=/workspace/scratch/g1; M=$W/runs/merged/hf_r0v/test
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $G/res/yard_hf_r0.parquet ] && [ -e $M/cands_s2.parquet ]; do sleep 60; done
export G1_PRED=$M G1_TABLE=$M/cands_s2.parquet G1_COL=s2 G1_IDS=/workspace/scratch/plan/hf925_ids.parquet G1_SOL=/workspace/scratch/plan/sol_hf925.parquet G1_RES=$G/res_hf
mkdir -p $G/res_hf
SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$G/yard_gray.log bash cpu.sh 8 $G/variants_g1.py '[{"tag":"base","kind":"base"}]'
say "base: $(grep -h '^base' $G/yard_gray.log | tail -1 | cut -c1-200)"
export G1_BASE=$G/res_hf/base.parquet
B='"kind":"infl","rows":"sweep","dend":16,"xmargin":16,"a_mode":"aw","a_max":16,"auto_K":true,"pick":"widest","dot_len":400,"stroke_nd":0,"max_dot":2000'
SPECS="[{\"tag\":\"s31like\",$B,\"K\":3.0,\"dec\":{\"max_jump\":256.0,\"max_gap\":8}},{\"tag\":\"s32\",$B,\"K\":3.8,\"wgam\":1.0,\"dec\":{\"max_jump\":256.0,\"max_gap\":8}},{\"tag\":\"s33\",$B,\"K\":3.7,\"wgam\":1.0,\"dec\":{\"max_jump\":512.0,\"max_gap\":8}},{\"tag\":\"s33_j1000\",$B,\"K\":3.7,\"wgam\":1.0,\"dec\":{\"max_jump\":1000.0,\"max_gap\":8}}]"
SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=$G/yard_gray.log bash cpu.sh 8 $G/variants_g1.py "$SPECS"
/workspace/env/bin/python -I - <<'PY' 2>&1 | grep -v -i warn
import sys, hashlib; sys.path.insert(0, '/workspace/rogii/work')
import numpy as np, pandas as pd
from lib import data
R = '/workspace/scratch/g1/res_hf'; P = data.TEST_MODE_P; wt = data.wells_table().set_index('id')
def pair(a, b):
    x = pd.read_parquet(f'{R}/{a}.parquet').s; y = pd.read_parquet(f'{R}/{b}.parquet').s; ids = x.index.intersection(y.index)
    d = (x[ids] - y[ids]) * 100; m = wt['mode'].reindex(ids); n_m = m.value_counts(); w = np.array([P[k] / n_m[k] for k in m]); w /= w.sum()
    dm = float((d * w).sum()); se = float(np.sqrt((w ** 2 * (d - dm) ** 2).sum())); h = np.array([int(hashlib.md5(i.encode()).hexdigest()[:8], 16) % 2 for i in ids])
    print(f"{a} - {b}: n {len(ids)} | plain {d.mean():+.3f} +- {d.std() / np.sqrt(len(d)):.3f} | rew {dm:+.3f} +- {se:.3f} | halves {d[h == 0].mean():+.3f} / {d[h == 1].mean():+.3f} | "
          + " ".join(f"{k}:{d[(m == k).values].mean():+.2f}" for k in sorted(m.unique())))
for a, b in (('s31like', 'base'), ('s32', 's31like'), ('s33', 's32'), ('s33_j1000', 's33')):
    try: pair(a, b)
    except Exception as e: print(a, b, 'missing', e)
PY
say "YARD GRAY DONE"
