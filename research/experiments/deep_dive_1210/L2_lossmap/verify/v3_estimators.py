"""VERIFY L2-F4: is the (mode x fam) estimate 'an outlier driven by two wells'? Compare mode-only vs mode x fam5 vs mode x fam2
with all wells, without the 2 most influential wells, without the 4 'misregistered' wells, and without all 5 zero wells.
Also: how much of the label-free predictor (s ~ unc + dis + mode) is just the mode term?"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
v = pd.read_parquet("/workspace/scratch/diag/L2_lossmap/verify/v1_wells.parquet")
t = data.test_table(); tr = data.wells_table(); tr = tr[tr.part != "b12"]
from collections import Counter
c = Counter(zip(tr.W, tr["mode"])); t["fam_n"] = [c.get(k, 0) for k in zip(t.W, t["mode"])]
E = [0, 1, 5, 20, 100, 10**9]; L = ["0", "1-4", "5-19", "20-99", "100+"]
t["fam"] = pd.cut(t.fam_n, E, right=False, labels=L).astype(str)
t["fam2"] = np.where(t.fam_n < 20, "u", "f"); v["fam2"] = np.where(v.fam_n < 20, "u", "f")
P = data.TEST_MODE_P
unf = lambda f: f in ("0", "1-4", "5-19")
def mode_only(vv):
    mm = vv.groupby("mode").s.mean(); return sum(P[m] * mm[m] for m in mm.index) / sum(P[m] for m in mm.index)
def cellest(vv, col):
    est = 0.0
    for (mo, fb), n in t.groupby(["mode", col]).size().items():
        g = vv[(vv["mode"] == mo) & (vv[col] == fb)]
        if len(g) == 0 and col == "fam": g = vv[(vv["mode"] == mo) & (vv.fam.map(unf) == unf(fb))]
        if len(g) == 0: g = vv[vv[col] == fb]
        est += n / len(t) * g.s.mean()
    return est
sets = {"all 415": [], "minus fc78d0f2,f8987ec5": ["fc78d0f2", "f8987ec5"], "minus 4 misregistered": ["fc78d0f2", "fb4c2baf", "fee92755", "fab67445"],
        "minus 5 zero wells": ["f8987ec5", "fb4c2baf", "fc78d0f2", "fee92755", "fff8a87b"],
        "minus 10 lowest wells": list(v.s.sort_values().head(10).index)}
print(f"{'set':28s} {'plain':>7s} {'mode':>7s} {'m x f5':>7s} {'m x f2':>7s} {'f5-mode pts':>11s}")
for nm, drop in sets.items():
    vv = v.drop(index=drop)
    a, b, cc = mode_only(vv), cellest(vv, "fam"), cellest(vv, "fam2")
    print(f"{nm:28s} {vv.s.mean():.4f} {a:.4f} {b:.4f} {cc:.4f} {100 * (b - a):+11.2f}")
# within-mode familiarity gap on b12, with/without zero wells, and medians (robust)
print("\nwithin-mode unfamiliar - familiar gap on b12 (mean / median), all wells | zero wells excluded")
for mo in ["bw", "pal", "rgb", "rgba"]:
    x = v[v["mode"] == mo]; xz = x[x.s > 0]
    g = lambda d: (d[d.fam2 == "u"].s.mean() - d[d.fam2 == "f"].s.mean()) * 100
    gm = lambda d: (d[d.fam2 == "u"].s.median() - d[d.fam2 == "f"].s.median()) * 100
    print(f"  {mo:5s} n_u {int((x.fam2 == 'u').sum()):3d} n_f {int((x.fam2 == 'f').sum()):3d} | mean gap {g(x):+6.2f} median gap {gm(x):+6.2f} | no-zero mean gap {g(xz):+6.2f}")
# label-free predictor: how much comes from mode alone? refit with mode only and compare predictions on test
