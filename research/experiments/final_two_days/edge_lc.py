"""learning curve of the edge selector: value on the 1,499 new wells (out of fold), trained on a share of the other new wells + b12; 2 repeats"""
import sys, os, numpy as np, lightgbm as lgb
X = "/workspace/scratch/fx"; src = open(f"{X}/strip_tab5.py").read(); i0 = src.index("COLS = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); COL = ns["COLS"]; C_ = [COL.index(c) for c in ("range", "slen", "room")]; DR = set("fw_own,fw_kept,fw_same,fw_bey,nw_bey,nw_hi,nw_same,zw_home,zw_strip,zw_bey,zw_in,zw_dz,zw_rel,nwin".split(",")); K = [j for j, c in enumerate(COL) if c not in DR]; bad = set(open(f"{X}/misplaced.txt").read().split())
def load(tab, o):
    A, V, W, ids = [], [], [], []
    for f in sorted(os.listdir(f"{X}/{tab}")):
        if not f.endswith(".npz"): continue
        d = np.load(f"{X}/{tab}/{f}"); Z, m = d["X"], d["m"]; k = (Z[:, C_[0]] >= 104) & (Z[:, C_[1]] >= 40) & (Z[:, C_[2]] >= 30); A.append(np.column_stack([Z[k][:, K], np.full(k.sum(), o)])); V.append(np.where(np.isfinite(m[k, 4]), m[k, 4], 0.)); W.append(np.full(k.sum(), len(ids))); ids.append(f[:-4])
    return np.concatenate(A), np.concatenate(V), np.concatenate(W), ids
XA, VA, WA, IA = load("strip_tab_x09", 0); XB, VB, WB, IB = load("strip_tab5v", 1); g = lambda v: np.where(v < 0, v * .4, v); VA, VB = g(VA), g(VB); okA = (VA != 0) & ~np.isin(WA, [i for i, w in enumerate(IA) if w in bad]); okB = (VB != 0) & ~np.isin(WB, [i for i, w in enumerate(IB) if w in bad])
P = dict(objective="binary", learning_rate=.03, num_leaves=8, min_data_in_leaf=100, feature_fraction=.5, bagging_fraction=.7, bagging_freq=1, lambda_l2=30., verbose=-1, num_threads=4, seed=3, deterministic=True, force_row_wise=True)
wt = lambda v: np.abs(v)
for fr in (0., .12, .25, .5, 1.):
    R = []
    for s in range(2):
        F = (np.random.default_rng(20 + s).permutation(len(IA)) % 5)[WA]; u = np.random.default_rng(70 + s).random(len(IA))[WA] < fr; p = np.zeros(len(VA))
        for f in range(5):
            tr = okA & (F != f) & u; x = np.concatenate([XA[tr], XB[okB]]); v = np.concatenate([VA[tr], VB[okB]]); w = np.minimum(np.abs(v), np.quantile(np.abs(v), .999)); b = lgb.train(P, lgb.Dataset(x, (v > 0).astype(int), weight=w / w.mean()), 250); p[F == f] = b.predict(XA[F == f])
        R.append([VA[p >= c].sum() * 415 / 1499 for c in (.15, .2, .25, .3, .4)])
    print(f"new wells in training ~{int(1499 * .8 * fr)} + 415: value at p >= .15 / .2 / .25 / .3 / .4: {np.round(np.mean(R, 0), 4).tolist()} | repeats {np.round([max(r) for r in R], 3).tolist()}", flush=True)
