"""Paired per-well comparison of two official-metric result files (same wells): plain and mode-reweighted difference
with standard errors; optionally split by wells in which the dump was substituted.
  python rib_pair.py <a per-well parquet> <b per-well parquet> [<_sub.parquet>]"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
a = pd.read_parquet(sys.argv[1]).s; b = pd.read_parquet(sys.argv[2]).s; ids = a.index.intersection(b.index); a = a[ids]; b = b[ids]
w = data.wells_table().set_index("id"); mode = w["mode"].reindex(ids); P = data.TEST_MODE_P
n_m = mode.value_counts(); wt = np.array([P[m] / n_m[m] for m in mode]); wt = wt / wt.sum()
def rep(mask, lab):
    d = (b - a)[mask]; ww = wt[mask.values] / wt[mask.values].sum(); dm = float((d * ww).sum()); se_w = float(np.sqrt((ww ** 2 * (d - dm) ** 2).sum()))
    print(f"{lab:34s} n {int(mask.sum()):4d} | a {a[mask].mean():.4f} b {b[mask].mean():.4f} | plain {d.mean() * 100:+.3f} +- {d.std() / np.sqrt(len(d)) * 100:.3f} pt | reweighted {dm * 100:+.3f} +- {se_w * 100:.3f} pt | better {int((d > 0.002).sum())} worse {int((d < -0.002).sum())}")
allm = pd.Series(True, index=ids); rep(allm, "all wells")
tot_plain = (b - a).mean() * 100; tot_rw = float(((b - a) * wt).sum()) * 100
print(f"reweighted levels: a {float((a * wt).sum()):.4f} b {float((b * wt).sum()):.4f}")
if len(sys.argv) > 3:
    s = pd.read_parquet(sys.argv[3]).set_index("id"); sub = pd.Series(ids.isin(s.index[s.regions_done > 0]), index=ids)
    rep(sub, "wells with substituted regions"); rep(~sub, "wells without (refit noise only)")
    d = (b - a); print(f"contribution to the total: substituted wells plain {d[sub].sum() / len(d) * 100:+.3f} pt, reweighted {float((d * wt)[sub].sum()) * 100:+.3f} pt | other wells plain {d[~sub].sum() / len(d) * 100:+.3f} pt, reweighted {float((d * wt)[~sub].sum()) * 100:+.3f} pt")
    for m in ("rgb", "rgba", "pal", "bw"):
        mm = sub & (mode == m)
        if mm.sum() >= 3: rep(mm, f"  substituted, {m}")
