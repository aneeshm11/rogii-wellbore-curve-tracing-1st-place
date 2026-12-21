"""Second pass of the keep/drop stage (out-of-fold stacking by well) and the risk-free 'fill empty windows' rule.
  bash cpu.sh 8 s2_lab2.py <val_pred_dir> <lab1.parquet (column base)> <out.parquet>"""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, log_loss
import stage2
PRED, LAB, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}
t0 = time.time(); d = stage2.load_table(PRED); b = pd.read_parquet(LAB, columns=["id", "ya", "k", "base"])
d = d.merge(b, on=["id", "ya", "k"], how="left"); d["s2"] = d["base"]
d2 = stage2.level2_features(d, col="s2"); F2 = list(stage2.FEATS) + list(stage2.L2_FEATS)
tr = d2[d2.counted & d2.paired.notna()].reset_index(drop=True); y = tr.paired.values
out = d2[["id", "ya", "k"]].copy(); out["base"] = d2["s2"].values
for name, P in (("l2", P2), ("l2small", {**stage2.LGB, "n_estimators": 400, "num_leaves": 15, "min_child_samples": 80})):
    oof = np.zeros(len(tr)); col = np.full(len(d2), np.nan)
    for a, bb in GroupKFold(n_splits=5).split(tr, y, tr.id):
        m = lgb.LGBMClassifier(**P).fit(tr.loc[a, F2], y[a]); oof[bb] = m.predict_proba(tr.loc[bb, F2])[:, 1]
        mk = d2.id.isin(set(tr.loc[bb, "id"])).values; col[mk] = m.predict_proba(d2.loc[mk, F2])[:, 1]
    out[name] = col
    print(f"{name:8s} AUC {roc_auc_score(y, tr.s2):.5f} -> {roc_auc_score(y, oof):.5f} | logloss {log_loss(y, np.clip(tr.s2, 1e-4, 1 - 1e-4)):.5f} -> {log_loss(y, np.clip(oof, 1e-4, 1 - 1e-4)):.5f} | {time.time() - t0:.0f}s", flush=True)
# fill: windows in which nothing is kept emit their best 1 / 2 candidates
g = out.groupby(["id", "ya"]); wmax = g.base.transform("max"); rk = g.base.rank(ascending=False, method="first"); empty = wmax < 0.35
print("windows:", g.ngroups, "| without a kept candidate:", int(out[empty].groupby(["id", "ya"]).ngroups), "in", out[empty].id.nunique(), "wells")
for k in (1, 2):
    out[f"fill{k}"] = np.where(empty & (rk <= k) & (out.base >= 0.01), 0.36, out.base)
out.to_parquet(OUT)
