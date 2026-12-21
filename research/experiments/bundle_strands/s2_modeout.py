"""Does the keep/drop model need training wells of the SAME scan mode?  (The rationale for cross-fitted first stages: the
model is fitted on 415 held-out wells with only 25 palette and 31 one-bit wells, the test set has 184 + 192.)
Same 5 folds; s0 = production (all modes in the training folds); sX = for palette / one-bit wells the models are fitted
WITHOUT any well of that mode.   bash cpu.sh 10 s2_modeout.py"""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import stage2
from lib import data
R = "/workspace/rogii/work/runs/merged/"; P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}; FE = list(stage2.FEATS)
b = stage2.load_table(R + "s13s_d10/val"); tb = b[b.counted & b.paired.notna()].reset_index(drop=True); mode = data.wells_table().set_index("id")["mode"]
fold = {}
for f, (a, te) in enumerate(GroupKFold(n_splits=5).split(tb, tb.paired, tb.id)):
    for w in tb.loc[te, "id"].unique(): fold[w] = f
b["s0"] = np.nan; b["sX"] = np.nan; bm = b.id.map(mode); tm = tb.id.map(mode); t0 = time.time()
for f in range(5):
    tr = tb.id.map(fold) != f; m = (b.id.map(fold) == f) | (~b.id.isin(fold.keys()) & (f == 0))
    mb = lgb.LGBMClassifier(**P2).fit(tb.loc[tr, FE], tb.loc[tr, "paired"]); p = mb.predict_proba(b.loc[m, FE])[:, 1]; b.loc[m, "s0"] = p; b.loc[m, "sX"] = p
    for md in ("pal", "bw"):
        mm = m & (bm == md)
        if mm.any():
            mx = lgb.LGBMClassifier(**P2).fit(tb.loc[tr & (tm != md), FE], tb.loc[tr & (tm != md), "paired"]); b.loc[mm, "sX"] = mx.predict_proba(b.loc[mm, FE])[:, 1]
    print(f"fold {f} done | {time.time() - t0:.0f}s", flush=True)
b[["id", "ya", "k", "s0", "sX"]].to_parquet("/workspace/scratch/bundle/modeout.parquet"); print("written")
