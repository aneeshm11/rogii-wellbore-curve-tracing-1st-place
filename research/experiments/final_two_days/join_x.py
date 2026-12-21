"""join selector: trained on b12 (production table) against trained on x09's unseen wells (5 folds by well), both scored on the unseen wells; first-order value in pt (full set of 1,499 wells = 100 %)"""
import os, numpy as np, lightgbm as lgb, pandas as pd, sys; sys.path.insert(0, "/workspace/rogii/work")
from sklearn.metrics import roc_auc_score
X_ = "/workspace/scratch/fx"; C = ["L", "Lrel", "e0", "e1", "xr", "before", "after", "plen", "ncross", "ypos", "f", "q0", "q1", "q0m", "q1m", "qmean", "src", "src_any", "same_w", "same_well", "back", "njump", "ink", "ink_any", "mode", "xlo", "xhi", "w0", "w1", "W"]; O = [C.index(c) for c in ("q0", "q1", "q0m", "q1m", "qmean", "src", "src_any")]; U = [i for i in range(len(C)) if i not in O]
def load(d): fs = sorted(f for f in os.listdir(d) if f.endswith(".npz")); D = [np.load(f"{d}/{f}") for f in fs]; return [f[:-4] for f in fs], np.concatenate([q["X"] for q in D]), np.concatenate([q["m"] for q in D]), np.concatenate([np.full(len(q["X"]), i) for i, q in enumerate(D)])
fa, Xa, Ma, Wa = load(f"{X_}/join_tab"); fb, Xb, Mb, Wb = load(f"{X_}/join_tab_x09"); big = Ma[:, 4] > 256; Xa, Ma, Wa = Xa[big], Ma[big], Wa[big]; bad = set(open(f"{X_}/misplaced.txt").read().split()); kb = ~np.array([fb[i] in bad for i in Wb]); Xb, Mb, Wb = Xb[kb], Mb[kb], Wb[kb]
P = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=100, feature_fraction=0.6, bagging_fraction=0.7, bagging_freq=1, lambda_l2=20.0, verbose=-1, num_threads=8, seed=3, deterministic=True, force_row_wise=True)
def prep(M): hit, net = M[:, 5], M[:, 6]; ok = np.isfinite(net); v = np.where(ok, net, 0); y = (hit >= .5).astype(int); w = np.where(ok, np.abs(net), 0); w = np.minimum(w, np.quantile(w[ok], .999)); return ok, v, y, w / w[ok].mean() + .05
oa, va, ya, wa = prep(Ma); ob, vb, yb, wb = prep(Mb); print(f"b12: {len(Xa)} joins, annotated {ya[oa].mean():.3f} (value-weighted {np.average(ya[oa], weights=wa[oa]):.3f}), all joined {va.sum():+.3f} pt | unseen: {len(Xb)} joins, annotated {yb[ob].mean():.3f} ({np.average(yb[ob], weights=wb[ob]):.3f}), all joined {vb.sum():+.3f} pt, perfect {vb[vb > 0].sum():+.3f}")
F = (np.random.default_rng(5).permutation(len(fb)) % 5)[Wb]; t = lambda x, y, w, u: lgb.train(P, lgb.Dataset(x[:, u], y, weight=w), 200); R = {}
R["b12, inputs without other models"] = t(Xa[oa], ya[oa], wa[oa], U).predict(Xb[:, U]); p = np.zeros(len(Xb)); q = np.zeros(len(Xb))
for f in range(5): a = ob & (F != f); p[F == f] = t(Xb[a], yb[a], wb[a], U).predict(Xb[F == f][:, U]); q[F == f] = t(np.concatenate([Xa[oa], Xb[a]]), np.r_[ya[oa], yb[a]], np.r_[wa[oa], wb[a]], U).predict(Xb[F == f][:, U])
R["unseen wells (out of fold)"] = p; R["both"] = q
for nm, z in R.items():
    print(f"{nm:34s} AUC {roc_auc_score(yb[ob], z[ob]):.3f} |", " ".join(f"p>={c}: {vb[z >= c].sum():+.3f} ({(z >= c).mean():.2f} joined, {yb[ob & (z >= c)].mean() if (ob & (z >= c)).any() else 0:.2f} true)" for c in (.2, .3, .4, .5, .6, .7, .8, .9)))
from lib import data
md = data.wells_table().set_index("id")["mode"]; mb = np.array([md[f] for f in fb])[Wb]; z, z0 = R["both"], R["b12, inputs without other models"]
for c in ("bw", "pal", "rgb", "rgba"): print(c, "value at p >= 0.4: b12 model", round(float(vb[(z0 >= .4) & (mb == c)].sum()), 3), "| both", round(float(vb[(z >= .4) & (mb == c)].sum()), 3), "| all joined", round(float(vb[mb == c].sum()), 3))
PWz = np.bincount(Wb, np.where(z >= .5, vb, 0), minlength=len(fb)) - np.bincount(Wb, np.where(z0 >= .4, vb, 0), minlength=len(fb)); print("difference per well (both at 0.5 - b12 model at 0.4): sum", round(float(PWz.sum()), 3), "better", int((PWz > 1e-5).sum()), "worse", int((PWz < -1e-5).sum()), "| without the two best", round(float(np.sort(PWz)[:-2].sum()), 3))
