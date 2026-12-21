"""CPU: how noisy is one second-stage fit, and does bagging help?   bash cpu.sh 8 tools/s2_bag.py <val_pred_dir> [n_bag=12]
Same 5 well-folds for every variant; official metric at tau 0.3 / 0.35 / 0.4; paired per-well comparison.
  single_s : one LightGBM (800 x 31, the production size) with seed s      (3 seeds -> noise of one fit)
  bag      : mean of n_bag models (seeds, row / column subsampling, three tree sizes)"""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data
import stage2
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

pred = sys.argv[1]; NB = int(sys.argv[2]) if len(sys.argv) > 2 else 12
t0 = time.time()
d = stage2.load_table(pred); FE = stage2.FEATS
tr = d[d.counted & d.paired.notna()].reset_index(drop=True)
folds = list(GroupKFold(n_splits=5).split(tr, tr.paired, tr.id))
BASE = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}
SIZES = [dict(n_estimators=800, num_leaves=31, min_child_samples=60), dict(n_estimators=1200, num_leaves=15, min_child_samples=40),
         dict(n_estimators=600, num_leaves=63, min_child_samples=80)]
variants = {f"single_{s}": [dict(BASE, random_state=s)] for s in (0, 1, 2)}
variants["bag"] = [dict(BASE, **SIZES[i % 3], random_state=100 + i, subsample=0.7, colsample_bytree=0.6) for i in range(NB)]
cols = {}
for name, plist in variants.items():
    col = np.full(len(d), np.nan)
    for f, (a, b) in enumerate(folds):
        te = d.id.isin(set(tr.loc[b, "id"])).values; acc = np.zeros(int(te.sum()))
        for p in plist:
            m = lgb.LGBMClassifier(**p).fit(tr.loc[a, FE], tr.loc[a, "paired"]); acc += m.predict_proba(d.loc[te, FE])[:, 1]
        col[te] = acc / len(plist)
    d[name] = col; cols[name] = col
    print(f"{name}: fitted ({time.time() - t0:.0f}s)", flush=True)
from sklearn.metrics import roc_auc_score, log_loss
k = d.counted & d.paired.notna()
for name in variants:
    print(f"{name}: AUC {roc_auc_score(d.paired[k], d[name][k]):.5f} | logloss {log_loss(d.paired[k], np.clip(d[name][k], 1e-4, 1 - 1e-4)):.5f}")
wells = data.wells_table(); mode = wells.set_index("id")["mode"]; P = data.TEST_MODE_P
parts = wells.set_index("id").loc[sorted(d.id.unique()), "part"].unique()
sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
pool = get_context("fork").Pool(8); res = {}
def rew(s):
    by = s.groupby(mode.loc[s.index]).mean(); return sum(P[q] * by[q] for q in by.index) / sum(P[q] for q in by.index)
for name in variants:
    for tau in (0.3, 0.35, 0.4):
        mean, pw = stage2.score_with(pred, d, name, tau, sol, pool=pool); s = pd.Series(pw).dropna(); res[(name, tau)] = s
        print(f"[{name} tau={tau}] mean {mean:.4f} | reweighted {rew(s):.4f}", flush=True)
pool.close(); pool.join()
best = {n: max((t for (m, t) in res if m == n), key=lambda t: rew(res[(n, t)])) for n in variants}
ref = res[("single_0", best["single_0"])]
for n in variants:
    s = res[(n, best[n])]; df = s - ref
    print(f"BEST {n} tau {best[n]}: mean {s.mean():.4f} reweighted {rew(s):.4f} | vs single_0: {df.mean():+.4f} +- {df.std() / np.sqrt(len(df)):.4f}, reweighted {rew(s) - rew(ref):+.4f}")
pd.DataFrame({f"{n}_{t}": v for (n, t), v in res.items()}).to_parquet(f"/workspace/scratch/s2bag_{os.path.basename(os.path.dirname(pred.rstrip('/')))}.parquet")
print(f"S2BAG FINISHED {time.time() - t0:.0f}s")
