"""Does adding candidates of TRAINING wells (all 1-bit / palette training wells + 520 others, dumps of 12-04) to the second
stage's training set repair the unseen-family penalty?  Leave-family-out on b12 with / without the extra rows, and the
ordinary well-grouped CV with the extra rows (must not cost anything where the family is already present).
  bash cpu.sh 8 s2_lfox.py <val_pred_dir> <out.parquet>"""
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
X = {}
for name, p in (("a", "/workspace/rogii/work/runs/a01r_s1024/pred_e12tr"), ("c", "/workspace/rogii/work/runs/c01_r3/pred_ftr")):
    x = stage2.load_table(p); x = x[x.counted & x.paired.notna() & (x.prob >= 0.05)].reset_index(drop=True); X[name] = x
    print(f"extra {name}: {x.id.nunique()} wells, {len(x)} labelled candidates, paired {x.paired.mean():.3f}, AUC of its class score {roc_auc_score(x.paired, x.prob):.4f}", flush=True)
print(f"b12: {tr.id.nunique()} wells, {len(tr)} labelled, paired {y.mean():.3f}, AUC of the class score {roc_auc_score(y, tr.prob):.4f} | {time.time() - t0:.0f}s", flush=True)
out = d[["id", "ya", "k"]].copy()
F_LFO = list(GroupKFold(n_splits=8).split(tr, y, fam)); F_WG = list(GroupKFold(n_splits=5).split(tr, y, tr.id))
def run(name, folds, extra, by_family, wx=1.0):
    oof = np.zeros(len(tr)); col = np.full(len(d), np.nan)
    for a, b in folds:
        Xt = tr.loc[a, FE]; yt = y[a]; sw = np.ones(len(a))
        if extra is not None:
            Xt = pd.concat([Xt, extra[FE]]); yt = np.r_[yt, extra.paired.values]; sw = np.r_[sw, np.full(len(extra), wx)]
        m = lgb.LGBMClassifier(**P2).fit(Xt, yt, sample_weight=sw); oof[b] = m.predict_proba(tr.loc[b, FE])[:, 1]
        mk = np.isin(famd, np.unique(fam[b])) if by_family else d.id.isin(set(tr.loc[b, "id"])).values
        col[mk] = m.predict_proba(d.loc[mk, FE])[:, 1]
    out[name] = col
    print(f"{name:10s} AUC {roc_auc_score(y, oof):.5f} | logloss {log_loss(y, np.clip(oof, 1e-4, 1 - 1e-4)):.5f} | {time.time() - t0:.0f}s", flush=True)
run("lfo_xa", F_LFO, X["a"], True); run("lfo_xc", F_LFO, X["c"], True); run("wg_xa", F_WG, X["a"], False); run("wg_xc", F_WG, X["c"], False)
run("lfo_xa03", F_LFO, X["a"], True, 0.3); run("wg_xa03", F_WG, X["a"], False, 0.3)
# the extra wells alone (no b12 at all): one model, applied to every b12 candidate
for nm in ("a", "c"):
    m = lgb.LGBMClassifier(**P2).fit(X[nm][FE], X[nm].paired.values); out[f"only_x{nm}"] = m.predict_proba(d[FE])[:, 1]
    print(f"only_x{nm}   AUC {roc_auc_score(y, m.predict_proba(tr[FE])[:, 1]):.5f} | {time.time() - t0:.0f}s", flush=True)
out.to_parquet(OUT)
