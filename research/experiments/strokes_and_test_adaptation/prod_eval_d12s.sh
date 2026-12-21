#!/usr/bin/env bash
# Production specialist d12s (d12 + bw/pal x4 + s24 hard-well labels): single pipeline, s24 fusion with d12s for d12 (held-out),
# then per-well comparison with s24 by mode: the specialist is meant for 1-bit / palette wells only (per-mode fusion).
set -uo pipefail
W=/workspace/rogii/work; cd $W; R=$W/runs; K=/workspace/scratch/pkg; G=/workspace/scratch/g1
say() { echo "$(date -u +%H:%M:%S) $*"; }
until [ -e $R/d12s/pred_fvall/DONE ]; do sleep 30; done            # held-out verdict first (the test dump finishes ~40 min later)
say "d12s held-out dump: $(ls $R/d12s/pred_fvall | grep -c npz)"
PN=s27s_d12s MEMBERS="d12s" ONLYVAL=1 bash $K/pipe_genN.sh > $W/logs/pipe_s27s_d12s.log 2>&1
say "single s27s_d12s: $(grep -h 'held-out CV' $W/logs/pipe_s27s_d12s.log | tail -1 | cut -c1-170)"
say "   (d12 single s15s_d12: $(grep -h '^BEST' $W/logs/pg_s15s_d12_cv.log | tail -1 | cut -c1-150))"
NAME=s35_d12s MF=$K/mf_s35_d12s.txt TAU=0.35 ONLYVAL=1 bash $K/fuse_final.sh > $W/logs/fz_s35_d12s.log 2>&1
say "fusion s35_d12s (held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_s35_d12s.log | cut -c1-200)"
say "reference s24 fused:          $(grep -h -E '^\[fused\]' $W/logs/fs_s24_fuse5g.log | cut -c1-200)"
say "PROD EVAL D12S DONE"
NAME=s36_add_d12s MF=/workspace/scratch/pkg/mf_s36_add_d12s.txt TAU=0.35 ONLYVAL=1 bash /workspace/scratch/pkg/fuse_final.sh > $W/logs/fz_s36_add_d12s.log 2>&1
say "fusion s36_add_d12s (6 members, held-out): $(grep -h -E '^\[fused\]' $W/logs/fs_s36_add_d12s.log | cut -c1-200)"
/workspace/env/bin/python -I - <<'PY' 2>&1 | grep -v -i warn
import sys; sys.path.insert(0, '/workspace/rogii/work')
import numpy as np, pandas as pd
from lib import data
F = '/workspace/scratch/fuse'; w = data.wells_table().set_index('id'); P = data.TEST_MODE_P
ref = pd.read_parquet(f'{F}/s24_fuse5g_fused.parquet').s
for nm in ('s35_d12s', 's36_add_d12s'):
    try: x = pd.read_parquet(f'{F}/{nm}_fused.parquet').s
    except Exception as e: print(nm, 'missing', e); continue
    ids = ref.index.intersection(x.index); d = (x[ids] - ref[ids]) * 100; m = w['mode'].reindex(ids)
    bp = m.isin(['bw', 'pal']).values
    comb = pd.Series(np.where(bp, x[ids], ref[ids]), index=ids)       # per-mode fusion: new fusion for 1-bit / palette wells only
    by = comb.groupby(m).mean(); rew = sum(P[k] * by[k] for k in by.index) / sum(P[k] for k in by.index)
    byr = ref[ids].groupby(m).mean(); rewr = sum(P[k] * byr[k] for k in byr.index) / sum(P[k] for k in byr.index)
    print(f"{nm} - s24: all {d.mean():+.3f} +- {d.std() / np.sqrt(len(d)):.3f} | bw {d[(m == 'bw').values].mean():+.2f} (n{int((m == 'bw').sum())}) pal {d[(m == 'pal').values].mean():+.2f} (n{int((m == 'pal').sum())}) rgb {d[(m == 'rgb').values].mean():+.2f} rgba {d[(m == 'rgba').values].mean():+.2f}"
          f" | per-mode combination: plain {comb.mean():.4f} rew {rew:.4f} vs s24 {ref[ids].mean():.4f} / {rewr:.4f} ({(rew - rewr) * 100:+.3f} pt rew)")
PY
say "PER-MODE CHECK DONE"
until [ -e $R/d12s/pred_ftest/DONE ]; do sleep 30; done
PN=s27s_d12s MEMBERS="d12s" bash $K/pipe_genN.sh > $W/logs/pipe_s27s_d12s_full.log 2>&1
say "test side of s27s_d12s: $(tail -1 $W/logs/pipe_s27s_d12s_full.log | cut -c1-120)"
say "D12S TEST SIDE DONE"
