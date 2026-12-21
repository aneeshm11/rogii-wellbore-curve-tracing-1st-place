"""Leave-family-out check of the second stage on one pipeline's held-out table, with / without the extra training-well rows
(the evidence behind family routing, repeated for a new first-stage model).   bash cpu.sh 8 s2_lfod.py <val_pred_dir> <out.parquet>"""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, log_loss
from lib import data
import stage2
PRED, OUT = sys.argv[1], sys.argv[2]
P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}
t0 = time.time(); d = stage2.load_table(PRED); FE = list(stage2.FEATS); W = data.wells_table().set_index("id")
tr = d[d.counted & d.paired.notna()].reset_index(drop=True); y = tr.paired.values
fam = (W.loc[tr.id, "W"].astype(str) + "_" + W.loc[tr.id, "mode"]).values; famd = (W.loc[d.id, "W"].astype(str) + "_" + W.loc[d.id, "mode"]).values
x = stage2.load_table("/workspace/rogii/work/runs/a01r_s1024/pred_e12tr"); x = x[x.counted & x.paired.notna() & (x.prob >= 0.05)].reset_index(drop=True)
fx = (W.loc[x.id.unique(), "W"].astype(str) + "_" + W.loc[x.id.unique(), "mode"]).value_counts()
print(f"b12: {tr.id.nunique()} wells, {len(tr)} labelled, AUC of the class score {roc_auc_score(y, tr.prob):.4f} | extra: {x.id.nunique()} wells, {len(x)} rows | {time.time() - t0:.0f}s", flush=True)
out = d[["id", "ya", "k"]].copy(); out["nx_fam"] = pd.Series(famd).map(fx).fillna(0).astype(int).values
F_LFO = list(GroupKFold(n_splits=8).split(tr, y, fam)); F_WG = list(GroupKFold(n_splits=5).split(tr, y, tr.id))
def run(name, folds, extra, by_family):
    oof = np.zeros(len(tr)); col = np.full(len(d), np.nan)
    for a, b in folds:
        Xt = tr.loc[a, FE]; yt = y[a]
        if extra is not None:
            Xt = pd.concat([Xt, extra[FE]]); yt = np.r_[yt, extra.paired.values]
        m = lgb.LGBMClassifier(**P2).fit(Xt, yt); oof[b] = m.predict_proba(tr.loc[b, FE])[:, 1]
        mk = np.isin(famd, np.unique(fam[b])) if by_family else d.id.isin(set(tr.loc[b, "id"])).values
        col[mk] = m.predict_proba(d.loc[mk, FE])[:, 1]
    out[name] = col
    print(f"{name:8s} AUC {roc_auc_score(y, oof):.5f} | logloss {log_loss(y, np.clip(oof, 1e-4, 1 - 1e-4)):.5f} | {time.time() - t0:.0f}s", flush=True)
run("wg", F_WG, None, False); run("lfo", F_LFO, None, True); run("lfo_xa", F_LFO, x, True); run("wg_xa", F_WG, x, False)
out.to_parquet(OUT); print("written", OUT)
