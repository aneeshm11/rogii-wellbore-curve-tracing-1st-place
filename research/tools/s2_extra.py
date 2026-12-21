"""CPU: do extra per-candidate features add to the second stage?   bash cpu.sh 8 tools/s2_extra.py <val_pred_dir> <extra.parquet> [cols]
Same 5 well-folds, production model size; base features vs base + extra (and chain means of the extra columns)."""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data
import stage2
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
pred, extra = sys.argv[1], sys.argv[2]
t0 = time.time(); d = stage2.load_table(pred); FE = list(stage2.FEATS)
x = pd.read_parquet(extra); cols = sys.argv[3].split(",") if len(sys.argv) > 3 else [c for c in x.columns if c not in ("id", "ya", "k")]
d = d.merge(x[["id", "ya", "k"] + cols], on=["id", "ya", "k"], how="left")
print("rows without extra features:", int(d[cols[0]].isna().sum()), "of", len(d))
for c in cols:
    d[c] = d[c].fillna(0.0)
    if "ch" in d: d[c + "_ch"] = d.groupby(["id", "ch"])[c].transform("mean")
    d[c + "_w"] = d.groupby(["id", "ya"])[c].transform("max")
XF = FE + cols + [c + "_ch" for c in cols if c + "_ch" in d] + [c + "_w" for c in cols]
tr = d[d.counted & d.paired.notna()].reset_index(drop=True)
print(f"AUC on counted candidates: second-stage input score {roc_auc_score(tr.paired, tr.prob):.4f} | " + " | ".join(f"{c} {roc_auc_score(tr.paired, tr[c]):.4f}" for c in cols[:2]))
folds = list(GroupKFold(n_splits=5).split(tr, tr.paired, tr.id))
P8 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}
for name, feats in (("base", FE), ("extra", XF)):
    col = np.full(len(d), np.nan); imp = np.zeros(len(feats))
    for a, b in folds:
        te = d.id.isin(set(tr.loc[b, "id"])).values
        m = lgb.LGBMClassifier(**P8).fit(tr.loc[a, feats], tr.loc[a, "paired"]); col[te] = m.predict_proba(d.loc[te, feats])[:, 1]; imp += m.booster_.feature_importance("gain")
    d[name] = col; k = (d.counted & d.paired.notna()).values
    print(f"{name}: AUC {roc_auc_score(d.paired[k], d[name][k]):.5f} | top by gain: " + ", ".join(f"{feats[i]}:{imp[i] / imp.sum():.3f}" for i in np.argsort(-imp)[:8]), flush=True)
wells = data.wells_table(); mode = wells.set_index("id")["mode"]; P = data.TEST_MODE_P
parts = wells.set_index("id").loc[sorted(d.id.unique()), "part"].unique()
sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
pool = get_context("fork").Pool(8); res = {}
def rew(s):
    by = s.groupby(mode.loc[s.index]).mean(); return sum(P[q] * by[q] for q in by.index) / sum(P[q] for q in by.index)
for name in ("base", "extra"):
    for tau in (0.3, 0.35, 0.4):
        mean, pw = stage2.score_with(pred, d, name, tau, sol, pool=pool); s = pd.Series(pw).dropna(); res[(name, tau)] = s
        print(f"[{name} tau={tau}] mean {mean:.4f} | reweighted {rew(s):.4f}", flush=True)
pool.close(); pool.join()
for tau in (0.3, 0.35, 0.4):
    df = res[("extra", tau)] - res[("base", tau)]
    print(f"extra - base at tau {tau}: plain {df.mean():+.4f} +- {df.std() / np.sqrt(len(df)):.4f} | reweighted {rew(res[('extra', tau)]) - rew(res[('base', tau)]):+.4f} | better {int((df > 0.002).sum())}, worse {int((df < -0.002).sum())}")
print(f"S2EXTRA FINISHED {time.time() - t0:.0f}s")
