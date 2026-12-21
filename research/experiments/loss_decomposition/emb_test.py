"""Is there unused keep/drop information in the first stage's query embeddings?  Held-out wells only (the first stage never
saw them), nested cross-validation by well so that nothing leaks:
  outer 5 folds: second stage (LightGBM, production size) with / without an embedding score as extra feature
  inner 4 folds: the embedding classifier's own out-of-fold score for the training wells of the outer fold
Also: the embedding score alone when its classifier is trained on 80 / 160 / all training wells (learning curve)."""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.decomposition import PCA
import stage2
PRED = sys.argv[1]; OUT = sys.argv[2]
t0 = time.time(); d = stage2.load_table(PRED); FE = [f for f in stage2.FEATS if f in d.columns]
assert "gi" in d.columns
E = np.zeros((len(d), 0)); parts = []; pos = []
for wid, g in d.groupby("id", sort=False):
    e = np.load(f"{PRED}/emb/{wid}.npy"); parts.append(e[g.gi.values].astype(np.float32)); pos.append(g.index.values)
Eall = np.concatenate(parts); order = np.concatenate(pos); X = np.empty_like(Eall); X[d.index.get_indexer(order)] = Eall
key = d.id + "_" + d.ch.astype(str); has = (d.ch >= 0).values; Xc = X.copy()
codes, _ = pd.factorize(key[has]); S = np.zeros((codes.max() + 1, X.shape[1])); np.add.at(S, codes, X[has]); n = np.bincount(codes); Xc[has] = (S[codes] / n[codes][:, None]).astype(np.float32)
# well-level context: mean embedding of the confident candidates of the well (what else is on this log)
conf = (d.prob >= 0.5).values; wc, _ = pd.factorize(d.id); Sw = np.zeros((wc.max() + 1, X.shape[1])); np.add.at(Sw, wc[conf], X[conf]); nw = np.maximum(np.bincount(wc[conf], minlength=wc.max() + 1), 1); Xw = (Sw[wc] / nw[wc][:, None]).astype(np.float32)
lab = (d.counted & d.paired.notna()).values; y = d.paired.fillna(0).values.astype(int); ids = d.id.values
print(f"{d.id.nunique()} wells, {len(d)} candidates, labelled {int(lab.sum())}, embedding dim {X.shape[1]}, features {len(FE)} | {time.time() - t0:.0f}s", flush=True)
P2 = dict(n_estimators=800, learning_rate=0.03, num_leaves=31, min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, n_jobs=8, verbose=-1)
PE = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=80, subsample=0.7, subsample_freq=1, colsample_bytree=0.4, reg_lambda=5.0, n_jobs=8, verbose=-1)

def emb_fit_predict(tr_idx, te_idx, ctx):
    """embedding classifier trained on rows tr_idx (labelled), applied to te_idx. ctx: use chain mean and well context."""
    rs = np.random.default_rng(0); sub = rs.choice(tr_idx, min(len(tr_idx), 150000), replace=False)
    pca = PCA(48, random_state=0).fit(X[sub])
    def tf(ix):
        a = pca.transform(X[ix]); b = pca.transform(Xc[ix]); out = [a, b, np.linalg.norm(X[ix] - Xc[ix], axis=1, keepdims=True)]
        if ctx: c = pca.transform(Xw[ix]); out += [c, a - c]
        return np.concatenate(out, 1).astype(np.float32)
    m = lgb.LGBMClassifier(**PE).fit(tf(tr_idx), y[tr_idx]); return m.predict_proba(tf(te_idx))[:, 1]

res = {k: np.full(len(d), np.nan) for k in ("s2_base", "s2_es", "s2_esw", "es", "esw", "es80", "es160")}
gkf = GroupKFold(5); L = np.flatnonzero(lab)
for f, (a, b) in enumerate(gkf.split(L, y[L], ids[L])):
    tr = L[a]; te_wells = set(ids[L[b]]); te_all = np.flatnonzero(np.isin(ids, list(te_wells))); te = L[b]
    es_tr = {c: np.zeros(len(tr)) for c in (0, 1)}
    for a2, b2 in GroupKFold(4).split(tr, y[tr], ids[tr]):                    # inner out-of-fold embedding score for the training wells
        for c in (0, 1): es_tr[c][b2] = emb_fit_predict(tr[a2], tr[b2], c)
    es_te = {c: emb_fit_predict(tr, te_all, c) for c in (0, 1)}
    res["es"][te_all] = es_te[0]; res["esw"][te_all] = es_te[1]
    uw = np.unique(ids[tr]); rs = np.random.default_rng(f)
    for nw_, name in ((80, "es80"), (160, "es160")):
        pick = set(rs.choice(uw, nw_, replace=False)); sub = tr[np.isin(ids[tr], list(pick))]; res[name][te_all] = emb_fit_predict(sub, te_all, 0)
    Ftr = d.iloc[tr][FE].reset_index(drop=True); Fte = d.iloc[te_all][FE].reset_index(drop=True)
    m0 = lgb.LGBMClassifier(**P2).fit(Ftr, y[tr]); res["s2_base"][te_all] = m0.predict_proba(Fte)[:, 1]
    for c, name in ((0, "s2_es"), (1, "s2_esw")):
        m1 = lgb.LGBMClassifier(**P2).fit(Ftr.assign(es=es_tr[c]), y[tr]); res[name][te_all] = m1.predict_proba(Fte.assign(es=es_te[c]))[:, 1]
    print(f"fold {f}: train wells {len(uw)}, test wells {len(te_wells)} | AUC base {roc_auc_score(y[te], res['s2_base'][te]):.4f} +es {roc_auc_score(y[te], res['s2_es'][te]):.4f} +es(ctx) {roc_auc_score(y[te], res['s2_esw'][te]):.4f} | es alone {roc_auc_score(y[te], res['es'][te]):.4f} ctx {roc_auc_score(y[te], res['esw'][te]):.4f} | prob {roc_auc_score(y[te], d.prob.values[te]):.4f} | {time.time() - t0:.0f}s", flush=True)
out = d[["id", "ya", "k"]].copy()
for k, v in res.items(): out[k] = v
out.to_parquet(OUT)
print("\nout-of-fold, all labelled candidates:")
for k in ("s2_base", "s2_es", "s2_esw", "es80", "es160", "es", "esw"):
    print(f"   {k:8s} AUC {roc_auc_score(y[L], res[k][L]):.4f} | logloss {log_loss(y[L], np.clip(res[k][L], 1e-4, 1 - 1e-4)):.4f}")
print(f"   class head AUC {roc_auc_score(y[L], d.prob.values[L]):.4f}")
