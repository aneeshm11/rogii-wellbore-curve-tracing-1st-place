"""Paired comparison of two runs scored on the same bench wells (b12 + out-of-fold bench wells of a fold model).
  FAM_SET=fold:0:2 python tools/arm_cmp.py <ref view> <arm view>      (views hold s2_perwell.parquet from stage2.py cv)"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data
import stage2
a_dir, b_dir = sys.argv[1], sys.argv[2]
W = data.wells_table().set_index("id"); P = data.TEST_MODE_P
def best(d, pre):
    t = pd.read_parquet(f"{d}/s2_perwell.parquet"); cols = [c for c in t.columns if c.startswith(pre)]
    def rew(c):
        by = t[c].groupby(W.loc[t.index, "mode"]).mean(); return sum(P[k] * by[k] for k in by.index if k in P) / sum(P[k] for k in by.index if k in P)
    c = max(cols, key=rew); return t[c].dropna(), c
for pre, kind in (("prob_", "raw first stage"), ("s2_", "with second stage (5-fold on the bench)")):
    a, ca = best(a_dir, pre); b, cb = best(b_dir, pre)
    ids = a.index.intersection(b.index); a = a[ids]; b = b[ids]; d = b - a
    mode = W.loc[ids, "mode"]; fa, _ = stage2.fam_counts(ids); unf = np.array([fa[i] < 20 for i in ids]); b12 = (W.loc[ids, "part"] == "b12").values
    def rw(x):
        by = x.groupby(mode).mean(); return sum(P[k] * by[k] for k in by.index if k in P) / sum(P[k] for k in by.index if k in P)
    print(f"--- {kind}: {len(ids)} wells ({ca} vs {cb})")
    print(f"   reference: plain {a.mean():.4f} reweighted {rw(a):.4f} | arm: plain {b.mean():.4f} reweighted {rw(b):.4f}")
    print(f"   arm - reference: plain {d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f} | reweighted {rw(d):+.4f} | better {int((d > 0.002).sum())}, worse {int((d < -0.002).sum())}")
    for name, m in (("b12", b12), ("out-of-fold bench wells", ~b12), ("unfamiliar to the model", unf), ("familiar", ~unf)):
        if m.sum(): print(f"     {name:26s} n {int(m.sum()):4d}: {d.values[m].mean():+.4f} +- {d.values[m].std() / np.sqrt(m.sum()):.4f}  (reference {a.values[m].mean():.4f})")
    print("     by mode: " + " | ".join(f"{k} (n {int((mode == k).sum())}) {d[mode == k].mean():+.4f} +- {d[mode == k].std() / np.sqrt((mode == k).sum()):.4f}" for k in ("bw", "pal", "rgb", "rgba") if (mode == k).sum()))
