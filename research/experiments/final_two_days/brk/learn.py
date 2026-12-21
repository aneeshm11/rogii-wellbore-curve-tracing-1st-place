"""correction of the fused keep score by continuity across window borders; out of fold by well; value against score >= .35"""
import os, numpy as np, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
X_ = "/workspace/scratch/fx"; src = open(f"{X_}/brk/feat.py").read(); i0 = src.index("COLS = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); C = ns["COLS"]; fs = sorted(f for f in os.listdir(f"{X_}/sl/cand_all") if f.endswith(".npz")); XX, M_, W = [], [], []
for i, f in enumerate(fs):
    a, b = np.load(f"{X_}/sl/cand_all/{f}"), np.load(f"{X_}/brk/v/{f}"); ix = {(int(p), int(q)): j for j, (p, q) in enumerate(b["key"])}; m = a["m"]; j = np.array([ix.get((int(r[0]), int(r[1])), -1) for r in m]); ok = j >= 0; XX.append(b["X"][j[ok]]); M_.append(m[ok]); W.append(np.full(ok.sum(), i))
X, m, W = np.concatenate(XX).astype(float), np.concatenate(M_), np.concatenate(W); y, ff, S, u = m[:, 3], m[:, 4], m[:, 5], m[:, 6]; ct = y >= 0; V = np.where(ct, np.where(y > 0, (ff - .5 * S) * u, -.5 * S * u), 0.); f = X[:, 0]; base = f >= .35; g = lambda c: X[:, C.index(c)]
def show(nm, p, ts):
    for t in ts: q = np.bincount(W, np.where(p >= t, V, 0) - np.where(base, V, 0), minlength=len(fs)); o = np.sort(q); print(f"  {nm:44s} {t}: {q.sum():+.4f} +- {np.sqrt(((q - q.mean()) ** 2).sum()):.4f} | w/o 2 best {q.sum() - o[-2:].sum():+.4f} | {int((q > 1e-4).sum())}/{int((q < -1e-4).sum())} | flips {int(((p >= t) & ~base & ct).sum())} in {int(((p < t) & base & ct).sum())} out")
bu = (g("top") > 0) & (g("first") == 0) & (g("pu") < .35); bd = (g("bot") > 0) & (g("last") == 0) & (g("pd") < .35); nb = bu.astype(int) + bd
print("counted candidates", int(ct.sum()), "| AUC of the score", round(roc_auc_score(y[ct] > 0, f[ct]), 4)); k = ct & base
for a in (0, 1, 2):
    for lo, hi in ((.35, .6), (.6, .9), (.9, .97), (.97, 1.01)): q = k & (nb == a) & (f >= lo) & (f < hi); print(f"   breaks {a}, score {lo}-{hi}: {int(q.sum()):6d} curves, true {np.mean(y[q] > 0) if q.any() else 0:.3f}, value of keeping them {V[q].sum():+.3f} pt")
lo = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3))); pu, pd_ = np.where(g("pu") < 0, .001, g("pu")), np.where(g("pd") < 0, .001, g("pd")); cu, cd = np.where(g("cu") < 0, .001, g("cu")), np.where(g("cd") < 0, .001, g("cd")); T, B = (g("top") > 0) & (g("first") == 0), (g("bot") > 0) & (g("last") == 0)
A = np.column_stack([lo(f), T, B, T * lo(pu), B * lo(pd_), T * lo(cu), B * lo(cd), bu, bd, bu & bd, g("rows"), np.log(g("nw"))]).astype(float); wt = np.abs(V); wt = np.minimum(wt, np.quantile(wt[ct], .995)); wt = wt / wt[ct].mean() + .05
for nm, w_ in (("logistic, weighted", wt), ("logistic, plain", np.ones(len(wt)))):
    p = np.zeros(len(X))
    for rep in range(3):
        F = (np.random.default_rng(rep).permutation(len(fs)) % 5)[W]
        for h in range(5): t = ct & (F != h); mu, sd = A[t].mean(0), A[t].std(0) + 1e-6; c = LogisticRegression(C=.05, max_iter=500).fit((A[t] - mu) / sd, y[t] > 0, sample_weight=w_[t]); p[F == h] += c.predict_proba((A[F == h] - mu) / sd)[:, 1] / 3
    print(nm, "AUC", round(roc_auc_score(y[ct] > 0, p[ct]), 4)); show(nm, p, (.35, .4, .45, .5, .55))
for nm, cols, wl in (("trees", list(range(len(C))), True), ("trees, plain", list(range(len(C))), False)):
    p = np.zeros(len(X)); Z = X[:, cols]
    for rep in range(3):
        F = (np.random.default_rng(rep).permutation(len(fs)) % 5)[W]
        for h in range(5): t = ct & (F != h); b = lgb.train(dict(objective="binary", learning_rate=.05, num_leaves=8, min_data_in_leaf=300, feature_fraction=.7, bagging_fraction=.7, bagging_freq=1, lambda_l2=50., verbose=-1, num_threads=4, seed=rep), lgb.Dataset(Z[t], (y[t] > 0).astype(int), weight=wt[t] if wl else None), 150); p[F == h] += b.predict(Z[F == h]) / 3
    print(nm, "AUC", round(roc_auc_score(y[ct] > 0, p[ct]), 4)); show(nm, p, (.35, .4, .45, .5, .55))
