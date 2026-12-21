"""Keep/drop stage under LEAVE-FAMILY-OUT validation. 245 test wells (24.5 %) belong to (width, mode) families that have
no well among the 415 held-out wells the second stage is fitted on; the usual CV (grouped by well) never tests that.
Folds here hold out whole families. Variants: production inputs, inputs without template identity (width, mode, absolute
position, colour), stronger regularisation.  Writes out-of-family score columns for the official metric.
  bash cpu.sh 8 s2_lfo.py <val_pred_dir> <out.parquet>"""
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
nf = pd.Series(fam).groupby(tr.id.values).first().value_counts()
print(f"{tr.id.nunique()} wells in {len(nf)} families (largest {nf.iloc[0]} wells, singletons {(nf == 1).sum()}) | {time.time() - t0:.0f}s", flush=True)
ident = ["Wimg", "mode_id"]; pos = ["x_mean", "x_min", "x_max", "ypos", "zw_edge", "trk_width"]; colr = ["c_r", "c_g", "c_b", "c_sat", "c_dark", "c_std", "cl_sat"]
VAR = {
    "lfo_base": (FE, {}),
    "lfo_noid": ([f for f in FE if f not in ident], {}),
    "lfo_noidpos": ([f for f in FE if f not in ident + pos], {}),
    "lfo_noidcol": ([f for f in FE if f not in ident + colr], {}),
    "lfo_noall": ([f for f in FE if f not in ident + pos + colr], {}),
    "lfo_reg": (FE, dict(n_estimators=400, num_leaves=15, min_child_samples=150, colsample_bytree=0.5)),
    "lfo_noid_reg": ([f for f in FE if f not in ident], dict(n_estimators=400, num_leaves=15, min_child_samples=150, colsample_bytree=0.5)),
}
out = d[["id", "ya", "k"]].copy(); folds = list(GroupKFold(n_splits=8).split(tr, y, fam))
for name, (F, kw) in VAR.items():
    oof = np.zeros(len(tr)); col = np.full(len(d), np.nan)
    for a, b in folds:
        m = lgb.LGBMClassifier(**{**P2, **kw}).fit(tr.loc[a, F], y[a]); oof[b] = m.predict_proba(tr.loc[b, F])[:, 1]
        mk = np.isin(famd, np.unique(fam[b])); col[mk] = m.predict_proba(d.loc[mk, F])[:, 1]
    out[name] = col
    print(f"{name:14s} feats {len(F):3d} | AUC {roc_auc_score(y, oof):.5f} | logloss {log_loss(y, np.clip(oof, 1e-4, 1 - 1e-4)):.5f} | {time.time() - t0:.0f}s", flush=True)
# reference: the same wells scored by the well-grouped CV with the family present (production regime), and the first stage alone
out.to_parquet(OUT)
print("class head alone: AUC", round(roc_auc_score(y, tr.prob), 5))
