"""Paired comparison of two single-model pipelines on b12 by image mode, scan width and template familiarity.
  python tools/cmp_modes.py <ref early dir> <arm early dir>     (folders written by tools/early_cv.sh)"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
os.environ.setdefault("FAM_SET", "all")
from lib import data
import stage2
a_dir, b_dir = sys.argv[1], sys.argv[2]
W = data.wells_table().set_index("id"); P = data.TEST_MODE_P
def best(d, pre):
    t = pd.read_parquet(f"{d}/s2_perwell.parquet"); cols = [c for c in t.columns if c.startswith(pre)]
    def rew(c):
        by = t[c].groupby(W.loc[t.index, "mode"]).mean(); return sum(P[k] * by[k] for k in by.index) / sum(P[k] for k in by.index)
    c = max(cols, key=rew); return t[c].dropna(), c, rew(c)
for pre, kind in (("prob_", "raw first stage"), ("s2_", "with second stage (5-fold)")):
    a, ca, ra = best(a_dir, pre); b, cb, rb = best(b_dir, pre)
    ids = a.index.intersection(b.index); a = a[ids]; b = b[ids]; d = b - a
    mode = W.loc[ids, "mode"].values; Wd = W.loc[ids, "W"].values
    fa, _ = stage2.fam_counts(ids); unf = np.array([fa[i] < 20 for i in ids])
    print(f"--- {kind}: reference {a.mean():.4f} / {ra:.4f} ({ca}) | arm {b.mean():.4f} / {rb:.4f} ({cb}) | arm - reference: plain {d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f}, reweighted {rb - ra:+.4f}")
    groups = [("palette", mode == "pal"), ("1-bit", mode == "bw"), ("rgb, width <= 1024", (mode == "rgb") & (Wd <= 1024)), ("rgb, width 1025-1500", (mode == "rgb") & (Wd > 1024) & (Wd <= 1500)),
              ("rgb, width > 1500", (mode == "rgb") & (Wd > 1500)), ("rgba", mode == "rgba"), ("all width <= 1024", Wd <= 1024), ("unfamiliar", unf), ("familiar", ~unf)]
    for name, m in groups:
        if m.sum() >= 3:
            print(f"     {name:22s} n {int(m.sum()):3d}: {d.values[m].mean():+.4f} +- {d.values[m].std() / np.sqrt(m.sum()):.4f}   (reference {a.values[m].mean():.4f}; better {int((d.values[m] > 0.002).sum())}, worse {int((d.values[m] < -0.002).sum())})")
