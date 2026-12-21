"""keep decision for nearly candidates re-learned with image features; out of fold by well; value relative to the present rule (score >= .35)"""
import os, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
X_ = "/workspace/scratch/fx/sl"; src = open(f"{X_}/cand.py").read(); i0 = src.index("COLS = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); C = ns["COLS"]; D_ = f"{X_}/cand_all"; fs = sorted(f for f in os.listdir(D_) if f.endswith(".npz")); D = [np.load(f"{D_}/{f}") for f in fs]; X = np.concatenate([d["X"] for d in D]); m = np.concatenate([d["m"] for d in D]); W = np.concatenate([np.full(len(d["X"]), i) for i, d in enumerate(D)]); y, ff, S, u = m[:, 3], m[:, 4], m[:, 5], m[:, 6]; ct = y >= 0; V = np.where(ct, np.where(y > 0, (ff - .5 * S) * u, -.5 * S * u), 0.); f = X[:, 0]; base = f >= .35
print(len(X), "candidates in", len(fs), "wells; counted", int(ct.sum()), "| true", int((y > 0).sum()), "| kept now", int((base & ct).sum()), "of which true", int((base & (y > 0)).sum()), "| dropped but true", int((~base & (y > 0)).sum())); print(f"value now {V[base].sum():+.3f} pt | perfect decisions {V[V > 0].sum():+.3f} pt | lost in wrongly kept {-V[base & (V < 0)].sum():.3f}, in wrongly dropped {V[~base & (V > 0)].sum():.3f}")
def show(nm, p, ts=(.3, .35, .4, .45, .5)):
    for t in ts: q = np.bincount(W, np.where(p >= t, V, 0) - np.where(base, V, 0), minlength=len(fs)); o = np.sort(q); print(f"  {nm:34s} p >= {t}: {q.sum():+.4f} +- {np.sqrt(((q - q.mean()) ** 2).sum()):.4f} | w/o 2 best {q.sum() - o[-2:].sum():+.4f} | {int((q > 1e-4).sum())}/{int((q < -1e-4).sum())}")
w = np.abs(V) + 1e-9; w = np.minimum(w, np.quantile(w[ct], .99)); w = w / w[ct].mean() + .05; tr0 = ct
def cv(cols, lv=8, nr=200, mdl=40, wt=True, reps=3):
    p = np.zeros(len(X)); A = X[:, cols]
    for rep in range(reps):
        F = (np.random.default_rng(rep).permutation(len(fs)) % 5)[W]
        for k in range(5): t = tr0 & (F != k); b = lgb.train(dict(objective="binary", learning_rate=.04, num_leaves=lv, min_data_in_leaf=max(mdl, 200), feature_fraction=.6, bagging_fraction=.7, bagging_freq=1, lambda_l2=20., verbose=-1, num_threads=4, seed=rep), lgb.Dataset(A[t], (y[t] > 0).astype(int), weight=w[t] if wt else None), nr); p[F == k] += b.predict(A[F == k]) / reps
    return p
print("AUC of the present score", round(roc_auc_score(y[ct] > 0, f[ct]), 4)); allc = list(range(len(C))); score = [C.index(c) for c in ("f", "n_kept", "rank", "near_f", "same_f", "same_x", "qual", "msc", "zfrac", "zc", "zmax", "nw", "W", "mode")]
base_c = np.array(C); img = [C.index(c) for c in ("ink", "sat", "r", "g", "b", "dark", "width", "side", "gap_n", "hue_cols", "wig", "res", "cov", "dl", "dr", "near")]
for nm, cols in (("score and context", score), ("with image features", allc), ("score + image only", [0] + img)):
    for wt in (True,): p = cv(cols, wt=wt); print(nm, "weighted" if wt else "plain", "AUC", round(roc_auc_score(y[ct] > 0, p[ct]), 4)); show(nm, p)
b = lgb.train(dict(objective="binary", learning_rate=.04, num_leaves=8, min_data_in_leaf=40, feature_fraction=.6, lambda_l2=20., verbose=-1, num_threads=4), lgb.Dataset(X[tr0], (y[tr0] > 0).astype(int), weight=w[tr0]), 200); im = b.feature_importance("gain"); o = np.argsort(-im)[:14]; print({C[i]: round(float(im[i] / im.sum()), 3) for i in o})
