"""keep/drop model of one adapted member with the unseen wells of x09 as further training data and a flag for the data source.   s2dom.py <member> <variant name> <weight of the new wells> <flag 0|1> [trees] [leaves]"""
import sys, os, json, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd, lightgbm as lgb
import stage2 as S
from multiprocessing import get_context
from lib import data
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, log_loss
if __name__ == "__main__":
    MEM, NM, XW, DOM = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]); NT = int(sys.argv[5]) if len(sys.argv) > 5 else 800; NL = int(sys.argv[6]) if len(sys.argv) > 6 else 31; t0 = time.time()
    R = "/workspace/rogii/work/runs/merged"; V = f"{R}/{MEM}/val"; bad = set(open("/workspace/scratch/fx/misplaced.txt").read().split()); d = S.load_table(V); tr = d[d.counted & d.paired.notna()].reset_index(drop=True); F = S.FEATS + (["dom"] if DOM else []); d["dom"] = 0.; tr["dom"] = 0.
    XT = None
    if XW > 0: x = S.load_table(f"{R}/x09/new"); XT = x[x.counted & x.paired.notna() & ~x.id.isin(bad)].reset_index(drop=True); XT["dom"] = 1.; del x
    P = {**S.LGB, "n_estimators": NT, "num_leaves": NL, "min_child_samples": 60}; oof = np.zeros(len(tr)); d["s2"] = np.nan
    for a, b in GroupKFold(n_splits=5).split(tr, tr.paired, tr.id):
        q = tr.loc[a]; q = q[~q.id.isin(bad)]; X = q[F]; y = q.paired; w = np.ones(len(q))
        if XT is not None: X = pd.concat([X, XT[F]]); y = pd.concat([y, XT.paired]); w = np.r_[w, np.full(len(XT), XW)]
        m = lgb.LGBMClassifier(**P).fit(X, y, sample_weight=w); oof[b] = m.predict_proba(tr.loc[b, F])[:, 1]; mk = d.id.isin(set(tr.loc[b, "id"])); d.loc[mk, "s2"] = m.predict_proba(d.loc[mk, F])[:, 1]
    g = ~tr.id.isin(bad); print(f"{MEM} {NM}: AUC {roc_auc_score(tr.paired[g], oof[g]):.4f} logloss {log_loss(tr.paired[g], np.clip(oof[g], 1e-4, 1 - 1e-4)):.4f} (wells with a right annotation) | {time.time() - t0:.0f}s", flush=True)
    d.drop(columns=["dom"]).to_parquet(f"{V}/cands_s2d_{NM}.parquet"); wells = data.wells_table(); sol = pd.read_csv("/workspace/rogii/data/train_curves_b12.csv", dtype={"id": str}); mode = wells.set_index("id")["mode"]; pool = get_context("fork").Pool(8)
    for tau in (.3, .35, .4, .45):
        mean, pw = S.score_with(V, d, "s2", tau, sol, pool=pool); s = pd.Series(pw).dropna(); by = s.groupby(mode.loc[s.index]).mean(); rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index); print(f"   tau {tau}: {mean:.4f} / {rew:.4f}", flush=True)
