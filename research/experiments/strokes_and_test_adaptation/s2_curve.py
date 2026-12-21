"""Learning curve of the keep/drop stage on the held-out wells: is it data-limited?
5-fold GroupKFold by well (as production); inside every training fold only a fraction r of the wells is used
(3 seeds for r < 1). Held-out folds are scored with the official metric at tau 0.35 (single-member pipeline).
  MIN_PROB=0 SUB_NDIGITS=1 DEC_JSON='{"wide":4.0,"sx":0,"sy":0}' bash cpu.sh 8 s2_curve.py <merged val dir>
"""
import sys, json, time
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.argv = sys.argv[:2] + [] if len(sys.argv) > 1 else sys.argv
import stage2 as S
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from lib import data

pred = sys.argv[1]
t0 = time.time()
d = S.load_table(pred)
tr = d[d.counted & d.paired.notna()].reset_index(drop=True)
wells = data.wells_table()
parts = wells.set_index("id").loc[sorted(d.id.unique()), "part"].unique()
sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
mode = wells.set_index("id")["mode"]
P2 = {**S.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}
folds = list(GroupKFold(n_splits=5).split(tr, tr.paired, tr.id))
pool = get_context("fork").Pool(8)
print(f"table {len(tr)} counted candidates in {tr.id.nunique()} wells | {time.time() - t0:.0f}s", flush=True)
base = None
for r in (1.0, 0.5, 0.25):
    for seed in ((0,) if r == 1.0 else (0, 1, 2)):
        rs = np.random.default_rng(seed)
        d["sx"] = np.nan; oof = np.zeros(len(tr))
        for a, b in folds:
            ids = np.array(sorted(tr.loc[a, "id"].unique()))
            keep = set(rs.choice(ids, size=max(10, int(round(r * len(ids)))), replace=False)) if r < 1.0 else set(ids)
            aa = a[tr.loc[a, "id"].isin(keep).values]
            mdl = lgb.LGBMClassifier(**P2)
            mdl.fit(tr.loc[aa, S.FEATS], tr.loc[aa, "paired"])
            oof[b] = mdl.predict_proba(tr.loc[b, S.FEATS])[:, 1]
            mk = d.id.isin(set(tr.loc[b, "id"]))
            d.loc[mk, "sx"] = mdl.predict_proba(d.loc[mk, S.FEATS])[:, 1]
        mean, pw = S.score_with(pred, d, "sx", 0.35, sol, pool=pool)
        s = pd.Series(pw).dropna(); by = s.groupby(mode.loc[s.index]).mean()
        rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
        line = f"r {r:.2f} seed {seed}: train wells/fold ~{int(round(r * 332))} | AUC {roc_auc_score(tr.paired, oof):.4f} | mean {mean:.4f} rew {rew:.4f}"
        if base is not None:
            dd = (s - base).dropna(); line += f" | vs r=1: {dd.mean() * 100:+.3f} +- {dd.std() / np.sqrt(len(dd)) * 100:.3f} pt"
        else:
            base = s
        print(line + f" | {time.time() - t0:.0f}s", flush=True)
pool.close(); pool.join()
