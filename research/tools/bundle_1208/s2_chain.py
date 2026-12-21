"""Does the first stage already see something in SOME windows of a curve (e.g. a printed label) that the keep/drop model
averages away?  Extra features per candidate from the whole chain of its curve: min / max / std of the model prob and of
the quality score over the chain's windows, the prob in the chain's first and last window, the number of windows.
Same folds; s0 = production features, sC = with the chain features."""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import stage2
R = "/workspace/rogii/work/runs/merged/"; P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}; FE = list(stage2.FEATS)
b = stage2.load_table(R + "s13s_d10/val"); print("chain-level features already in the model:", [f for f in FE if f.startswith("ch") or "ch" in f.split("_")], flush=True)
g = b.groupby(["id", "ch"]); b["cx_pmin"] = g.prob.transform("min"); b["cx_pmax"] = g.prob.transform("max"); b["cx_pstd"] = g.prob.transform("std").fillna(0); b["cx_n"] = g.prob.transform("size").astype(np.float32)
b["cx_qmin"] = g.qual.transform("min"); b["cx_qmax"] = g.qual.transform("max")
o = b.sort_values(["id", "ch", "ya"]); first = o.groupby(["id", "ch"]).prob.first(); last = o.groupby(["id", "ch"]).prob.last()
b["cx_pfirst"] = pd.MultiIndex.from_frame(b[["id", "ch"]]).map(first); b["cx_plast"] = pd.MultiIndex.from_frame(b[["id", "ch"]]).map(last); b["cx_dev"] = b.prob - g.prob.transform("mean")
FC = FE + ["cx_pmin", "cx_pmax", "cx_pstd", "cx_n", "cx_qmin", "cx_qmax", "cx_pfirst", "cx_plast", "cx_dev"]
tb = b[b.counted & b.paired.notna()].reset_index(drop=True); fold = {}
for f, (a, te) in enumerate(GroupKFold(n_splits=5).split(tb, tb.paired, tb.id)):
    for w in tb.loc[te, "id"].unique(): fold[w] = f
b["s0"] = np.nan; b["sC"] = np.nan; t0 = time.time()
for f in range(5):
    tr = tb.id.map(fold) != f; m = (b.id.map(fold) == f) | (~b.id.isin(fold.keys()) & (f == 0))
    b.loc[m, "s0"] = lgb.LGBMClassifier(**P2).fit(tb.loc[tr, FE], tb.loc[tr, "paired"]).predict_proba(b.loc[m, FE])[:, 1]
    mdl = lgb.LGBMClassifier(**P2).fit(tb.loc[tr, FC], tb.loc[tr, "paired"]); b.loc[m, "sC"] = mdl.predict_proba(b.loc[m, FC])[:, 1]
    print(f"fold {f} done | {time.time() - t0:.0f}s", flush=True)
imp = pd.Series(mdl.booster_.feature_importance("gain"), index=FC); imp = imp / imp.sum(); print("gain share of the chain features (last fold):", imp[[c for c in FC if c.startswith("cx_")]].round(4).to_dict())
b[["id", "ya", "k", "s0", "sC"]].to_parquet("/workspace/scratch/bundle/chainf.parquet"); print("written")
