"""Keep/drop-stage variants on the production candidate table, all out-of-fold by well (same 5 folds as production).
Writes one score column per variant; the official metric is run on the columns afterwards (tools/dec_eval.py).
  bash cpu.sh 8 s2_lab.py <val_pred_dir> <out.parquet> [variants,comma]"""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, log_loss
from lib import data
import stage2
sys.path.insert(0, "/workspace/scratch/pkg"); import s2_feats

PRED, OUT = sys.argv[1], sys.argv[2]
WANT = sys.argv[3].split(",") if len(sys.argv) > 3 else None
P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}
t0 = time.time(); d = stage2.load_table(PRED); d = s2_feats.add_edge(d); FE = list(stage2.FEATS)
tr = d[d.counted & d.paired.notna()].reset_index(drop=True); y = tr.paired.values
cw = s2_feats.cell_weights(tr.id.values)
print(f"{d.id.nunique()} wells, {len(d)} candidates, labelled {len(tr)} | cell weights: min {cw.min():.2f} max {cw.max():.2f} | {time.time() - t0:.0f}s", flush=True)
VAR = {   # name: (features, sample weight, seeds, params)
    "base": (FE, None, [None], {}),
    "wt": (FE, cw, [None], {}),
    "wt05": (FE, cw ** 0.5, [None], {}),
    "fam": (FE + stage2.FAM_FEATS, None, [None], {}),
    "edge": (FE + s2_feats.EDGE, None, [None], {}),
    "edge_fam_wt05": (FE + s2_feats.EDGE + stage2.FAM_FEATS, cw ** 0.5, [None], {}),
    "bag4": (FE, None, [11, 22, 33, 44], {}),
    "bag4_edge": (FE + s2_feats.EDGE, None, [11, 22, 33, 44], {}),
}
if WANT: VAR = {k: v for k, v in VAR.items() if k in WANT}
out = d[["id", "ya", "k"]].copy(); folds = list(GroupKFold(n_splits=5).split(tr, y, tr.id))
for name, (F, sw, seeds, kw) in VAR.items():
    oof = np.zeros(len(tr)); col = np.full(len(d), np.nan)
    for a, b in folds:
        ps = np.zeros(len(b)); mk = d.id.isin(set(tr.loc[b, "id"])).values; pm = np.zeros(int(mk.sum()))
        for sd in seeds:
            p = {**P2, **kw}
            if sd is not None: p.update(random_state=sd, subsample_seed=sd, feature_fraction_seed=sd, bagging_seed=sd)
            m = lgb.LGBMClassifier(**p).fit(tr.loc[a, F], y[a], sample_weight=None if sw is None else sw[a])
            ps += m.predict_proba(tr.loc[b, F])[:, 1] / len(seeds); pm += m.predict_proba(d.loc[mk, F])[:, 1] / len(seeds)
        oof[b] = ps; col[mk] = pm
    out[name] = col
    print(f"{name:14s} AUC {roc_auc_score(y, oof):.5f} | logloss {log_loss(y, np.clip(oof, 1e-4, 1 - 1e-4)):.5f} | weighted logloss {log_loss(y, np.clip(oof, 1e-4, 1 - 1e-4), sample_weight=cw):.5f} | {time.time() - t0:.0f}s", flush=True)
out.to_parquet(OUT)
if os.path.exists(f"{PRED}/cands_s2.parquet") and "base" in out:
    s = pd.read_parquet(f"{PRED}/cands_s2.parquet", columns=["id", "ya", "k", "s2"]).merge(out[["id", "ya", "k", "base"]], on=["id", "ya", "k"])
    print(f"replication of the production score: corr {np.corrcoef(s.s2, s.base)[0, 1]:.5f} | decisions that differ at 0.35: {int(((s.s2 >= 0.35) != (s.base >= 0.35)).sum())} of {len(s)}")
