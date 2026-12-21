"""learning curve of the long-join selector: out-of-fold value with a share of the training wells, 6 repeats"""
import os, numpy as np, lightgbm as lgb
TD = "/workspace/scratch/fx/" + os.environ.get("JT", "join_tab2v"); fs = sorted(f for f in os.listdir(TD) if f.endswith(".npz")); D = [np.load(f"{TD}/{f}") for f in fs]; X = np.concatenate([d["X"] for d in D]); M = np.concatenate([d["m"] for d in D]); W = np.concatenate([np.full(len(d["X"]), i) for i, d in enumerate(D)]); Lj, hit, net = M[:, 4], M[:, 5], M[:, 6]; ok = np.isfinite(net); v = np.where(ok, net, 0)
y = (hit >= .5).astype(int); wt = np.where(ok, np.abs(net), 0); wt = np.minimum(wt, np.quantile(wt[ok], .999)); wt = wt / wt[ok].mean() + .05; P = dict(objective="binary", learning_rate=.05, num_leaves=15, min_data_in_leaf=100, feature_fraction=.6, bagging_fraction=.7, bagging_freq=1, lambda_l2=20., verbose=-1, num_threads=4, seed=3, deterministic=True, force_row_wise=True)
from sklearn.metrics import roc_auc_score
big = ok & (Lj > 256); print(len(fs), "wells", len(X), "joins, perfect choice", round(v[(v > 0) & (Lj > 256)].sum(), 3), "pt")
for fr in (.15, .3, .6, 1.):
    r = []
    for s in range(6):
        F = (np.random.default_rng(50 + s).permutation(len(fs)) % 5)[W]; u = np.random.default_rng(90 + s).random(len(fs))[W] < fr; p = np.zeros(len(X))
        for f in range(5): tr = ok & (F != f) & u; p[F == f] = lgb.train(dict(P, min_data_in_leaf=max(10, int(100 * fr))), lgb.Dataset(X[tr], y[tr], weight=wt[tr]), 200).predict(X[F == f])
        r.append([roc_auc_score(y[big], p[big])] + [v[(Lj > 256) & (p >= c)].sum() for c in (.3, .4, .5)])
    r = np.array(r); print(f"share {fr}: ~{int(len(fs) * .8 * fr)} wells | AUC {r[:, 0].mean():.4f} | value at p >= .3 / .4 / .5: {np.round(r[:, 1:].mean(0), 4).tolist()} +- {np.round(r[:, 1:].std(0), 4).tolist()}")
