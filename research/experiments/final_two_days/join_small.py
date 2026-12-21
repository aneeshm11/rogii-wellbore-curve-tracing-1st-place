import os, numpy as np, lightgbm as lgb
X_ = "/workspace/scratch/fx"; TD = f"{X_}/join_tab_s"; fs = sorted(f for f in os.listdir(TD) if f.endswith(".npz")); D = [np.load(f"{TD}/{f}") for f in fs]; X = np.concatenate([d["X"] for d in D]); M = np.concatenate([d["m"] for d in D]); W = np.concatenate([np.full(len(d["X"]), i) for i, d in enumerate(D)]); Lj, hit, net = M[:, 4], M[:, 5], M[:, 6]; ok = np.isfinite(net); v = np.where(ok, net, 0)
def show(nm, m): w = np.bincount(W[m], v[m], minlength=len(fs)); o = np.sort(w); print(f"  {nm:40s} joins {int(m.sum()):7d} | true {np.nanmean(hit[m & ok] >= .8) if (m & ok).any() else 0:.3f} | {v[m].sum():+.4f} pt | best 2 wells {o[-2:].sum():+.4f} worst 2 {o[:2].sum():+.4f} | wells better {int((w > 1e-4).sum())} worse {int((w < -1e-4).sum())}")
for a, b in ((40, 64), (64, 96), (96, 128), (128, 192), (192, 256)): show(f"{a}-{b} px, all joined (= now)", (Lj > a) & (Lj <= b)); show(f"{a}-{b} px, perfect choice", (Lj > a) & (Lj <= b) & (v > 0))
y = (hit >= .5).astype(int); wt = np.where(ok, np.abs(net), 0); wt = np.minimum(wt, np.quantile(wt[ok], .999)); wt = wt / wt[ok].mean() + .05; F = (np.random.default_rng(5).permutation(len(fs)) % 5)[W]
P = dict(objective="binary", learning_rate=.05, num_leaves=15, min_data_in_leaf=100, feature_fraction=.6, bagging_fraction=.7, bagging_freq=1, lambda_l2=20., verbose=-1, num_threads=9, seed=3, deterministic=True, force_row_wise=True); p = np.zeros(len(X))
for f in range(5): tr = ok & (F != f); p[F == f] = lgb.train(P, lgb.Dataset(X[tr], y[tr], weight=wt[tr]), 250).predict(X[F == f])
show("all 40-256 joined (= now)", Lj > 0)
for c in (.03, .05, .08, .1, .15, .2, .3): show(f"joined only where p >= {c}", p >= c)
