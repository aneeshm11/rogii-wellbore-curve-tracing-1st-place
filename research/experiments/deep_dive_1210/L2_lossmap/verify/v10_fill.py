"""VERIFY calibration basis (L2-F4): the b12 reference of submission 15 is computed WITHOUT the fill rule that the test
submission uses. Apply the fill rule (pkg_1208/fill_table.py logic: top candidate of a window with max f in [0.05, 0.35)
lifted to 0.36) to the b12 table and score it officially."""
import sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data
import stage2
V = "/workspace/scratch/diag/L2_lossmap"
PRED = "/workspace/scratch/diag/shared/best_val"
d = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "ya", "k", "f"])
s = d.f.astype(float).fillna(0.0); tau, floor = 0.35, 0.05
g = d.assign(_s=s).groupby(["id", "ya"])._s
mx = g.transform("max"); top = (s == mx) & (g.rank(method="first", ascending=False) == 1)
lift = top & (mx < tau) & (mx >= floor)
d["ff"] = np.where(lift, tau + 0.01, s)
print("windows lifted", int(lift.sum()), "in", d.loc[lift, "id"].nunique(), "wells", flush=True)
w = data.wells_table(); mode = w.set_index("id")["mode"]
sol = pd.read_csv("/workspace/rogii/data/train_curves_b12.csv", dtype={"id": str})
wt = pd.read_parquet(f"{V}/verify/v1_wells.parquet").w
pool = get_context("fork").Pool(8)
mean, pw = stage2.score_with(PRED, d[["id", "ya", "k", "ff"]], "ff", tau, sol, pool=pool); pool.close(); pool.join()
s1 = pd.Series(pw).dropna(); s1.to_frame("s").to_parquet(f"{V}/verify/v10_fill.parquet")
s0 = pd.read_parquet(f"{V}/verify/v2_f.parquet").s.reindex(s1.index)
by = s1.groupby(mode.loc[s1.index]).mean(); rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
dd = s1 - s0; byd = dd.groupby(mode.loc[dd.index]).mean()
print(f"with fill: plain {s1.mean():.5f} ({dd.mean() * 100:+.3f}) | mode-rew {rew:.5f} ({sum(data.TEST_MODE_P[k] * byd[k] for k in byd.index) / sum(data.TEST_MODE_P[k] for k in byd.index) * 100:+.3f})"
      f" | test mode x fam {(wt.reindex(s1.index) * s1).sum():.5f} ({(wt.reindex(dd.index) * dd).sum() * 100:+.3f}) | wells changed {(dd.abs() > 1e-6).sum()} (better {(dd > 1e-6).sum()}, worse {(dd < -1e-6).sum()})")
print(dd[dd.abs() > 1e-6].sort_values().round(4).to_dict())
