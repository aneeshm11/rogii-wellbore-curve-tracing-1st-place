"""CPU: an honest classifier on the first stage's query embeddings.

The class head of the first stage is fitted on its own training wells and over-fits them (training class loss 0.28,
held-out 0.39). A cross-fitted model gives out-of-fold candidates WITH their query embeddings for wells it never saw;
a classifier trained on those embeddings (candidate + mean over its chain) cannot have memorised anything.

  bash cpu.sh 8 tools/embscore.py <oof_pred_dir> <apply_dir[,apply_dir...]> [n_folds] ['{"pca":64, ...lightgbm params}']
Writes <dir>/es.parquet (id, ya, k, es) for the out-of-fold wells (cross-fitted by well) and for every apply dir
(model fitted on all out-of-fold wells). The embedding space belongs to one first-stage model: run once per model."""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")

OOF = sys.argv[1]
APPLY = [a for a in sys.argv[2].split(",") if a and a != "-"]
NF = int(sys.argv[3]) if len(sys.argv) > 3 else 4
KW = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}
PCA_D = int(KW.pop("pca", 64))
PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=80, subsample=0.7, subsample_freq=1, colsample_bytree=0.4,
              reg_lambda=5.0, n_jobs=8, verbose=-1)
PARAMS.update(KW)


def load(pred):
    d = pd.read_parquet(f"{pred}/cands.parquet", columns=["id", "ya", "k", "gi", "ch", "prob", "paired", "counted"])
    assert (d.gi >= 0).all(), f"{pred}: table has no dump positions (gi) - rebuild it"
    E = np.zeros((len(d), 0), np.float32); parts = []; pos = []
    for wid, g in d.groupby("id", sort=False):
        e = np.load(f"{pred}/emb/{wid}.npy")
        parts.append(e[g.gi.values].astype(np.float32)); pos.append(g.index.values)
    E = np.concatenate(parts); order = np.concatenate(pos)
    X = np.empty_like(E); X[order] = E                      # rows of X in table order
    # chain mean (a candidate without a chain: its own embedding)
    key = d.id + "_" + d.ch.astype(str)
    has = (d.ch >= 0).values
    Xc = X.copy()
    if has.any():
        codes, _ = pd.factorize(key[has])
        S = np.zeros((codes.max() + 1, X.shape[1]), np.float64); np.add.at(S, codes, X[has]); n = np.bincount(codes).astype(np.float64)
        Xc[has] = (S[codes] / n[codes][:, None]).astype(np.float32)
    d["ch_n"] = 1.0
    if has.any():
        d.loc[has, "ch_n"] = n[codes]
    return d, X, Xc


if __name__ == "__main__":
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    from sklearn.decomposition import PCA
    t0 = time.time()
    d, X, Xc = load(OOF)
    lab = (d.counted & d.paired.notna()).values
    print(f"out-of-fold: {d.id.nunique()} wells, {len(d)} candidates, labelled {int(lab.sum())}, embedding dim {X.shape[1]}, {time.time() - t0:.0f}s", flush=True)
    if PCA_D:
        rs = np.random.default_rng(0); sub = rs.choice(len(X), min(len(X), 300000), replace=False)
        pca = PCA(PCA_D, random_state=0).fit(X[sub])
        tf = lambda A, B: np.concatenate([pca.transform(A), pca.transform(B), np.linalg.norm(A - B, axis=1, keepdims=True)], 1).astype(np.float32)
        print(f"pca {PCA_D}: explained variance {pca.explained_variance_ratio_.sum():.3f}", flush=True)
    else:
        tf = lambda A, B: np.concatenate([A, B], 1)
    def feats(dd, A, B):
        return np.concatenate([tf(A, B), dd[["ch_n"]].values.astype(np.float32)], 1)
    F = feats(d, X, Xc); y = d.paired.fillna(0).values
    wells = d.id.values
    es = np.full(len(d), np.nan)
    uw = np.unique(wells); fold_of = {w: i % NF for i, w in enumerate(np.random.default_rng(0).permutation(uw))}
    fw = np.array([fold_of[w] for w in wells])
    for f in range(NF):
        tr = lab & (fw != f); te = fw == f
        m = lgb.LGBMClassifier(**PARAMS).fit(F[tr], y[tr])
        es[te] = m.predict_proba(F[te])[:, 1]
        print(f"  fold {f}: train {int(tr.sum())} -> AUC on held-out wells: class score {roc_auc_score(y[te & lab], d.prob.values[te & lab]):.4f} | embedding classifier {roc_auc_score(y[te & lab], es[te & lab]):.4f} | {time.time() - t0:.0f}s", flush=True)
    d["es"] = es
    d[["id", "ya", "k", "es"]].to_parquet(f"{OOF}/es.parquet")
    lp = np.clip(d.prob.values[lab], 1e-4, 1 - 1e-4); le = np.clip(es[lab], 1e-4, 1 - 1e-4)
    ll = lambda p: float(-(y[lab] * np.log(p) + (1 - y[lab]) * np.log(1 - p)).mean())
    print(f"OUT-OF-FOLD: AUC class score {roc_auc_score(y[lab], lp):.4f} -> embedding classifier {roc_auc_score(y[lab], le):.4f} | log loss {ll(lp):.4f} -> {ll(le):.4f}", flush=True)
    final = lgb.LGBMClassifier(**PARAMS).fit(F[lab], y[lab])
    for a in APPLY:
        da, Xa, Xca = load(a)
        da["es"] = final.predict_proba(feats(da, Xa, Xca))[:, 1]
        da[["id", "ya", "k", "es"]].to_parquet(f"{a}/es.parquet")
        la = (da.counted & da.paired.notna()).values
        msg = ""
        if la.sum() > 100 and da.paired[la].nunique() == 2:
            msg = f" | AUC class score {roc_auc_score(da.paired[la], da.prob[la]):.4f} -> embedding classifier {roc_auc_score(da.paired[la], da.es[la]):.4f}"
        print(f"applied to {a}: {da.id.nunique()} wells, {len(da)} candidates{msg}", flush=True)
    print(f"done {time.time() - t0:.0f}s")
