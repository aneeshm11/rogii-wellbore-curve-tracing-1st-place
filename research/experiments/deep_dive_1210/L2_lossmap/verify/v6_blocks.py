"""VERIFY L2-F7: test-weighted ladder blocks (decisions / tracing / coverage) by mode x fam2, with my own weights (v1), and
the same after removing the 4 misregistered wells (weights recomputed). Also L2-F1 paired fused - d10 per block."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
from collections import Counter
V = "/workspace/scratch/diag/L2_lossmap"
VARS = ["base", "selection", "geometry", "sel+geo", "sel+geo+cover"]
lf = pd.read_parquet(f"{V}/ladder_f/ladder_f_0.35.parquet").groupby("id")[VARS].mean()
ld = pd.read_parquet("/workspace/rogii/work/runs/merged/s13s_d10/val/ladder_s2_0.35.parquet").groupby("id")[VARS].mean()
v = pd.read_parquet(f"{V}/verify/v1_wells.parquet")
t = data.test_table(); tr = data.wells_table(); tr = tr[tr.part != "b12"]
c = Counter(zip(tr.W, tr["mode"])); t["fam_n"] = [c.get(k, 0) for k in zip(t.W, t["mode"])]
E = [0, 1, 5, 20, 100, 10**9]; L = ["0", "1-4", "5-19", "20-99", "100+"]; t["fam"] = pd.cut(t.fam_n, E, right=False, labels=L).astype(str)
unf = lambda f: f in ("0", "1-4", "5-19")
def weights(vv):
    w = pd.Series(0.0, index=vv.index)
    for (mo, fb), n in t.groupby(["mode", "fam"]).size().items():
        idx = vv.index[(vv["mode"] == mo) & (vv.fam == fb)]
        if len(idx) == 0: idx = vv.index[(vv["mode"] == mo) & (vv.fam.map(unf) == unf(fb))]
        if len(idx) == 0: idx = vv.index[vv.fam == fb]
        w[idx] += n / len(t) / len(idx)
    return w
def blocks(lad, w):
    l = lad.loc[w.index]
    return pd.Series({"base": (w * l["base"]).sum(), "decisions": (w * (l["selection"] - l["base"])).sum() * 100,
                      "tracing": (w * (l["sel+geo"] - l["selection"])).sum() * 100, "coverage": (w * (l["sel+geo+cover"] - l["sel+geo"])).sum() * 100,
                      "residual": (w * (1 - l["sel+geo+cover"])).sum() * 100})
w = weights(v)
print("all wells, fused:", blocks(lf, w).round(3).to_dict())
print("all wells, d10:  ", blocks(ld, w).round(3).to_dict())
mis = ["fc78d0f2", "fb4c2baf", "fee92755", "fab67445"]
w2 = weights(v.drop(index=mis))
print("without 4 misregistered, fused:", blocks(lf, w2).round(3).to_dict())
# contribution of the 4 wells themselves (with full weights)
l4 = lf.loc[mis]
print("the 4 wells' own test-weighted loss pts: %.3f (coverage part %.3f)" % ((w[mis] * (1 - l4["base"])).sum() * 100, (w[mis] * (l4["sel+geo+cover"] - l4["sel+geo"])).sum() * 100))
# by mode x fam2 (test pts = within-cell sums with full weights)
v["fam2"] = np.where(v.fam_n < 20, "unfam", "fam")
rows = []
for (mo, f2), g in v.groupby(["mode", "fam2"]):
    ww = w[g.index]; l = lf.loc[g.index]
    rows.append(dict(mode=mo, fam2=f2, wells=len(g), test_w=ww.sum(), loss=(ww * (1 - l["base"])).sum() * 100, dec=(ww * (l["selection"] - l["base"])).sum() * 100,
                     trc=(ww * (l["sel+geo"] - l["selection"])).sum() * 100, cov=(ww * (l["sel+geo+cover"] - l["sel+geo"])).sum() * 100))
print(pd.DataFrame(rows).round(3).to_string(index=False))
