"""12-20: edge-strip selector on wells no model part has seen.  tables strip_tab_x09 (new wells, single model) and strip_tab5v (b12, fusion); values in points of a 415-well set (x09 rescaled);
a wrong flag costs NEGW x the loss of leaving the strip out (split treatment).     x09_eval.py <section 1-6> <old|all inputs> <wide|std strips>"""
import os, sys, numpy as np, lightgbm as lgb
SEC, INP, SET = sys.argv[1:4]; X_ = "/workspace/scratch/fx"; src = open(f"{X_}/strip_tab5.py").read(); i0 = src.index("COLS = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); C = ns["COLS"]; OLD = 37; NEG = float(os.environ.get("NEGW", 0.4))
XT = os.environ.get("XTAB", f"{X_}/strip_tab_x09").split(","); BT_ = os.environ.get("BTAB", f"{X_}/strip_tab5v"); NX = float(os.environ.get("NX", 1499))
def load(ds):
    fs = [f"{d}/{f}" for d in ds for f in sorted(os.listdir(d)) if f.endswith(".npz")]; D = [np.load(f) for f in fs]; X = np.concatenate([q["X"] for q in D]); M = np.concatenate([q["m"] for q in D]); W = np.concatenate([np.full(len(q["X"]), i) for i, q in enumerate(D)])
    if SET == "std": k = (X[:, C.index("range")] >= 104) & (X[:, C.index("slen")] >= 40) & (X[:, C.index("room")] >= 30); X, M, W = X[k], M[k], W[k]
    return fs, X, M, W
fb, Xb, Mb, Wb = load([BT_]); fx, Xx, Mx, Wx = load(XT); vb, vx = np.nan_to_num(Mb[:, 4]), np.nan_to_num(Mx[:, 4]) * 415.0 / NX; vb, vx = np.where(vb < 0, NEG * vb, vb), np.where(vx < 0, NEG * vx, vx)
if SEC == "1" and INP == "old": print(f"[{SET}] b12: {len(fb)} wells, {len(vb)} strips, saved curves {int((vb > 0).sum())} in {len(set(Wb[vb > 0]))} wells, perfect choice {vb[vb > 0].sum():+.3f} pt | new: {len(fx)} wells, {len(vx)} strips, saved {int((vx > 0).sum())} in {len(set(Wx[vx > 0]))} wells, perfect {vx[vx > 0].sum():+.3f} pt, all flagged {vx.sum():+.3f}")
P = dict(objective="binary", learning_rate=0.03, num_leaves=8, min_data_in_leaf=100, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=30.0, verbose=-1, num_threads=4, deterministic=True, force_row_wise=True)
def prep(X, v): m = v != 0; w = np.abs(v[m]); w = np.minimum(w, np.quantile(w, .999)); return X[m], (v[m] > 0).astype(int), w / w.mean()
def fit(X, y, w, s, nr=250, **k): return lgb.train(dict(P, seed=3 + s, **k), lgb.Dataset(X, y, weight=w), nr)
def show(nm, p, v, W, n, cuts=(.05, .1, .15, .2, .25, .3, .4)):
    out = []
    for c in cuts: q = np.bincount(W[p >= c], v[p >= c], minlength=n); o = np.sort(q); out.append(f"{c}: {q.sum():+.3f}+-{np.sqrt(((q - q.mean()) ** 2).sum()):.3f} (w/o 5 best {q.sum() - o[-5:].sum():+.3f}; {int((q > 1e-4).sum())}/{int((q < -1e-4).sum())})")
    print(f"{nm}\n     " + "\n     ".join(out), flush=True)
def cv(X, v, W, n, cols, extra=None, reps=3, we=1.0, **k):
    p = np.zeros(len(X)); X = X[:, cols]
    for rep in range(reps):
        F = (np.random.default_rng(20 + rep).permutation(n) % 5)[W]
        for f in range(5):
            tr = F != f; a, y, w = prep(X[tr], v[tr])
            if extra is not None: a2, y2, w2 = prep(extra[0][:, cols], extra[1]); a = np.concatenate([a, a2]); y = np.r_[y, y2]; w = np.r_[w, w2 * we]
            p[F == f] += fit(a, y, w, rep, **k).predict(X[F == f]) / reps
    return p
cols = list(range(OLD)) if INP == "old" else list(range(Xb.shape[1])); nm = f"{INP} inputs, {SET} strips"; big = dict(num_leaves=31, min_data_in_leaf=400, nr=400)
if SEC == "1": a, y, w = prep(Xb[:, cols], vb); p = np.mean([fit(a, y, w, s).predict(Xx[:, cols]) for s in range(3)], 0); show(f"1) trained on b12, applied to the new wells, {nm}", p, vx, Wx, len(fx))
if SEC == "2": p = cv(Xx, vx, Wx, len(fx), cols); show(f"2) cross-validation inside the new wells, {nm}", p, vx, Wx, len(fx))
if SEC == "3": a, y, w = prep(Xx[:, cols], vx); p = np.mean([fit(a, y, w, s).predict(Xb[:, cols]) for s in range(3)], 0); show(f"3) trained on the new wells only, applied to b12, {nm}", p, vb, Wb, len(fb))
if SEC == "4": p = cv(Xb, vb, Wb, len(fb), cols, extra=(Xx, vx)); show(f"4) b12 cross-validated with the new wells added, {nm}", p, vb, Wb, len(fb))
if SEC == "5": p = cv(Xx, vx, Wx, len(fx), cols, extra=(Xb, vb)); show(f"5) new wells cross-validated with b12 added, {nm}", p, vx, Wx, len(fx))
if SEC == "6": p = cv(Xb, vb, Wb, len(fb), cols, extra=(Xx, vx), **big); show(f"6) as 4 with larger trees, {nm}", p, vb, Wb, len(fb))
np.save(f"{X_}/x09_p{SEC}_{INP}_{SET}.npy", p)
