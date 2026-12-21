"""Does the keep/drop model gain from knowing which candidates are specialist strands?  Same folds as the controlled
comparison; sB = production features, sF = + flag `is_sp` (+ `in_reg`: the window has a substituted region).
  bash cpu.sh 10 s2_flag.py <merged name> <subwin parquet>"""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import stage2
R = "/workspace/rogii/work/runs/merged/"; V = sys.argv[1]; SW = pd.read_parquet(sys.argv[2])
P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}; FE = list(stage2.FEATS)
t0 = time.time(); b = stage2.load_table(R + "s13s_d10/val"); tb = b[b.counted & b.paired.notna()].reset_index(drop=True)
fold = {}
for f, (a, te) in enumerate(GroupKFold(n_splits=5).split(tb, tb.paired, tb.id)):
    for w in tb.loc[te, "id"].unique(): fold[w] = f
t = stage2.load_table(R + V + "/val"); t = t.merge(SW, on=["id", "ya"], how="left")
t["in_reg"] = t.n_keep.notna().astype(np.float32); t["is_sp"] = ((t.k >= t.n_keep.fillna(1e9))).astype(np.float32)
print("rows", len(t), "| specialist strands", int(t.is_sp.sum()), "| rows in windows with a region", int(t.in_reg.sum()), flush=True)
t["sB"] = np.nan; t["sF"] = np.nan; FF = FE + ["is_sp", "in_reg"]
for f in range(5):
    tr_ids = {w for w, ff in fold.items() if ff != f}; te_ids = {w for w, ff in fold.items() if ff == f}
    m = t.id.isin(te_ids) | (~t.id.isin(fold.keys()) & (f == 0)); y = t[t.counted & t.paired.notna() & t.id.isin(tr_ids)]
    t.loc[m, "sB"] = lgb.LGBMClassifier(**P2).fit(y[FE], y.paired).predict_proba(t.loc[m, FE])[:, 1]
    t.loc[m, "sF"] = lgb.LGBMClassifier(**P2).fit(y[FF], y.paired).predict_proba(t.loc[m, FF])[:, 1]
    print(f"fold {f} done | {time.time() - t0:.0f}s", flush=True)
t[["id", "ya", "k", "sB", "sF", "is_sp", "in_reg"]].to_parquet(f"/workspace/scratch/bundle/flag_{V}.parquet"); print("written")
