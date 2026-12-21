"""Controlled test of the seam cut: ONE assignment of wells to folds (from the uncut table) for every variant.
  sA: second-stage models fitted on the UNCUT table, applied to the cut table's candidates of the held-out wells
  sB: models fitted on the cut table (same folds), applied to its held-out wells
The uncut table scored by the uncut models is the reference (column s0). Differences are then due to the cuts alone."""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import stage2
R = "/workspace/rogii/work/runs/merged/"; G = "/workspace/scratch/geo/"
VARS = sys.argv[1].split(","); P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}; FE = list(stage2.FEATS)
t0 = time.time(); b = stage2.load_table(R + "s13s_d10/val"); tb = b[b.counted & b.paired.notna()].reset_index(drop=True)
fold = {}
for f, (a, te) in enumerate(GroupKFold(n_splits=5).split(tb, tb.paired, tb.id)):
    for w in tb.loc[te, "id"].unique(): fold[w] = f
b["s0"] = np.nan; V = {}
for v in VARS:
    t = stage2.load_table(R + v + "/val"); t["sA"] = np.nan; t["sB"] = np.nan; V[v] = t
for f in range(5):
    tr_ids = {w for w, ff in fold.items() if ff != f}; te_ids = {w for w, ff in fold.items() if ff == f}
    x = tb[tb.id.isin(tr_ids)]; mb = lgb.LGBMClassifier(**P2).fit(x[FE], x.paired)
    m = b.id.isin(te_ids) | (~b.id.isin(fold.keys()) & (f == 0)); b.loc[m, "s0"] = mb.predict_proba(b.loc[m, FE])[:, 1]
    for v, t in V.items():
        m = t.id.isin(te_ids) | (~t.id.isin(fold.keys()) & (f == 0)); t.loc[m, "sA"] = mb.predict_proba(t.loc[m, FE])[:, 1]
        y = t[t.counted & t.paired.notna() & t.id.isin(tr_ids)]; mc = lgb.LGBMClassifier(**P2).fit(y[FE], y.paired)
        t.loc[m, "sB"] = mc.predict_proba(t.loc[m, FE])[:, 1]
    print(f"fold {f} done | {time.time() - t0:.0f}s", flush=True)
b[["id", "ya", "k", "s0"]].to_parquet(os.environ.get("CTRL_BASE_OUT", G + "ctrl_base.parquet"))
for v, t in V.items(): t[["id", "ya", "k", "sA", "sB"]].to_parquet(G + f"ctrl_{v}.parquet")
print("written", VARS)
