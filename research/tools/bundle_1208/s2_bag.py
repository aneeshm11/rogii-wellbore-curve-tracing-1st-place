"""Does bagging the keep/drop model help?  Same 5 folds for both: s0 = one fit per fold (production), sbag = mean of NB
fits per fold, each on a bootstrap sample of the training WELLS with its own seed.   bash cpu.sh 10 s2_bag.py <merged name> [NB=8]"""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import stage2
R = "/workspace/rogii/work/runs/merged/"; V = sys.argv[1]; NB = int(sys.argv[2]) if len(sys.argv) > 2 else 8
P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}; FE = list(stage2.FEATS)
t0 = time.time(); b = stage2.load_table(R + V + "/val"); tb = b[b.counted & b.paired.notna()].reset_index(drop=True)
fold = {}
for f, (a, te) in enumerate(GroupKFold(n_splits=5).split(tb, tb.paired, tb.id)):
    for w in tb.loc[te, "id"].unique(): fold[w] = f
b["s0"] = np.nan; b["sbag"] = np.nan; b["sbag4"] = np.nan
for f in range(5):
    tr_ids = sorted(w for w, ff in fold.items() if ff != f); te_ids = {w for w, ff in fold.items() if ff == f}
    x = tb[tb.id.isin(tr_ids)]; m = b.id.isin(te_ids) | (~b.id.isin(fold.keys()) & (f == 0)); X = b.loc[m, FE]
    b.loc[m, "s0"] = lgb.LGBMClassifier(**P2).fit(x[FE], x.paired).predict_proba(X)[:, 1]
    acc = np.zeros(int(m.sum())); grp = {w: g for w, g in x.groupby("id")}
    for k in range(NB):
        rng = np.random.default_rng(1000 * f + k); pick = rng.choice(tr_ids, len(tr_ids), replace=True)
        xb = pd.concat([grp[w] for w in pick]); pk = dict(P2); pk["random_state"] = 100 + k; pk["seed"] = 100 + k
        acc += lgb.LGBMClassifier(**pk).fit(xb[FE], xb.paired).predict_proba(X)[:, 1]
        if k == 3: b.loc[m, "sbag4"] = acc / 4
    b.loc[m, "sbag"] = acc / NB
    print(f"fold {f} done | {time.time() - t0:.0f}s", flush=True)
b[["id", "ya", "k", "s0", "sbag", "sbag4"]].to_parquet(f"/workspace/scratch/bundle/bag_{V}.parquet"); print("written", V, NB)
