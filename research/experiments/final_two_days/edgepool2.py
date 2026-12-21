"""second step of the edge selector: LightGBM on (own p, pooled p statistics of the same track edge over the well, the same for the other curves) -> value out of fold on both sets"""
import sys, os, numpy as np, lightgbm as lgb
src = open("/workspace/scratch/fx/edgepool.py").read(); exec(src[:src.index("for tab, pd_, n, nm in")])
COL = ns["COLS"]
def load2(tab, pd_):
    R = []
    for f in sorted(os.listdir(f"{X}/{tab}")):
        if not f.endswith(".npz"): continue
        d = np.load(f"{X}/{tab}/{f}"); Z, m = d["X"], d["m"]; k = (Z[:, C_[0]] >= 104) & (Z[:, C_[1]] >= 40) & (Z[:, C_[2]] >= 30); Z, m = Z[k], m[k]; q = np.load(f"{X}/{pd_}/{f[:-4]}.npy"); R.append((f[:-4], m, q[:, 4], Z))
    return R
def feats(m, p, Z):
    s = Z[:, COL.index("slen")]; f_ = Z[:, COL.index("f")]; o = np.zeros((len(m), 11), np.float32); lp = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); nwt = len(np.unique(m[:, 0]))
    for side in (0, 1):
        a = np.flatnonzero(m[:, 2] == side)
        if len(a) == 0: continue
        t = a[np.argsort(m[a, 3])]; x = m[t, 3]; g = np.concatenate([[0], np.cumsum(np.diff(x) > 8)])
        for j in np.unique(g): r = t[g == j]; w = s[r]; n = len(r); o[r, 0] = (p[r] * w).sum() / w.sum(); o[r, 1] = (lp[r] * w).sum() / w.sum(); o[r, 2] = np.median(p[r]); o[r, 3] = np.quantile(p[r], .8); o[r, 4] = np.quantile(p[r], .2); o[r, 5] = len(np.unique(m[r, 0])) / max(1, nwt); o[r, 6] = n; o[r, 7] = np.average(f_[r], weights=w); o[r, 8] = np.median(s[r])
    o[:, 9] = p; o[:, 10] = s; return np.column_stack([o, f_, Z[:, COL.index("dz")], Z[:, COL.index("W")]])
A = load2("strip_tab_x09", "strip_x09cv"); B = load2("strip_tab5v", "strip_x1"); D = [(w, m, p, Z, 0) for w, m, p, Z in A] + [(w, m, p, Z, 1) for w, m, p, Z in B]; bad = set(open(f"{X}/misplaced.txt").read().split())
Xa = np.concatenate([feats(m, p, Z) for _, m, p, Z, _ in D]); W = np.concatenate([np.full(len(m), i) for i, (_, m, _, _, _) in enumerate(D)]); S = np.array([d[4] for d in D])[W]; P = np.concatenate([p for _, _, p, _, _ in D]); net = np.concatenate([np.where(np.isfinite(m[:, 4]), m[:, 4], 0.) for _, m, _, _, _ in D]); net[S == 0] *= 415 / 1499; neg = np.where(net < 0, net * .4, net); ok = (net != 0) & ~np.array([D[i][0] in bad for i in range(len(D))])[W]
raw = np.where(S == 0, neg * 1499 / 415, neg); wt = np.abs(raw); wt = np.minimum(wt, np.quantile(wt[ok], .999)); wt = wt / wt[ok].mean(); y = (net > 0).astype(int); q = np.zeros(len(P))
PR = dict(objective="binary", learning_rate=.03, num_leaves=6, min_data_in_leaf=300, feature_fraction=.6, bagging_fraction=.7, bagging_freq=1, lambda_l2=50., verbose=-1, num_threads=4, seed=3, deterministic=True, force_row_wise=True)
for rep in range(3):
    F = (np.random.default_rng(40 + rep).permutation(len(D)) % 5)[W]
    for f in range(5): tr = ok & (F != f); q[F == f] += lgb.train(dict(PR, seed=rep), lgb.Dataset(Xa[tr], y[tr], weight=wt[tr]), 150).predict(Xa[F == f]) / 3
for s_, nm, n in ((0, "new wells", 1499), (1, "b12", 415)):
    for t, z in (("window alone", P), ("half pooled", .5 * Xa[:, 0] + .5 * P), ("second step", q)):
        r = []
        for c in (.1, .15, .2, .25, .3, .4): m = (S == s_) & (z >= c); w = np.bincount(W[m], neg[m], minlength=len(D)); r.append(f"{c}: {neg[m].sum():+.3f}")
        print(f"{nm:10s} {t:14s} " + " | ".join(r))
