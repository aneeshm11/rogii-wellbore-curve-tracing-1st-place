"""12-19: stroke-row ranker. LightGBM on the hit share of the production stroke, 5 folds by well; out-of-fold p for every eligible row.
  rk_train.py <feature dir> <out dir> [drop feature names, comma separated] [per-curve sample]   -> <out>/<wid>.npz (ya, k, row, p) + model.txt (all wells)"""
import sys, os, time, json
import numpy as np, pandas as pd, lightgbm as lgb
from multiprocessing import get_context
FD, OUT = sys.argv[1:3]; DROP = set((sys.argv[3] if len(sys.argv) > 3 else "").split(",")) - {""}; NS = int(sys.argv[4]) if len(sys.argv) > 4 else 24
src = open("/workspace/scratch/fx/rk_feat.py").read(); i0 = src.index("NAMES = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); NAMES = ns["NAMES"]
USE = [i for i, n in enumerate(NAMES) if n not in DROP]; T = 9
P = dict(objective="cross_entropy", learning_rate=0.08, num_leaves=63, min_data_in_leaf=400, feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=T, max_bin=127)


def samp(f):
    z = np.load(f"{FD}/{f}"); y = z["y"]; ok = np.isfinite(y); g = z["ya"].astype(np.int64) * 1000 + z["k"]; r = np.random.default_rng(abs(hash(f)) % 2**32).random(len(y)); r[~ok] = 9
    o = np.lexsort((r, g)); gs = g[o]; st = np.r_[True, gs[1:] != gs[:-1]]; pos = np.arange(len(o)) - np.maximum.accumulate(np.where(st, np.arange(len(o)), 0)); s = o[(pos < NS) & (r[o] < 9)]
    return z["X"][s][:, USE], y[s], g[s]


if __name__ == "__main__":
    t0 = time.time(); os.makedirs(OUT, exist_ok=True); files = sorted(f for f in os.listdir(FD) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(T) as pool: S = pool.map(samp, files, chunksize=4)
    fold = np.random.default_rng(7).permutation(len(files)) % 5; wt = []
    for x, y, g in S:                                            # every well counts the same, every curve in it as well
        _, inv, c = np.unique(g, return_inverse=True, return_counts=True) if len(g) else (0, np.zeros(0, int), np.ones(1)); w = 1.0 / c[inv] if len(g) else np.zeros(0); wt.append(w / max(w.sum(), 1e-9) * np.sqrt(max(len(c), 1)))
    X = np.concatenate([s[0] for s in S]); Y = np.concatenate([s[1] for s in S]); W = np.concatenate(wt); W = W / W.mean(); F = np.concatenate([np.full(len(s[1]), fold[i]) for i, s in enumerate(S)])
    print(f"rows {len(Y)} | hit share {np.average(Y, weights=W):.4f} | {time.time() - t0:.0f}s", flush=True); B = {}; oof = np.zeros(len(Y))
    for f in range(5):
        tr = F != f; B[f] = lgb.train(P, lgb.Dataset(X[tr], Y[tr], weight=W[tr]), num_boost_round=220); oof[~tr] = B[f].predict(X[~tr], num_threads=T)
    from sklearn.metrics import roc_auc_score
    yb = (Y >= 0.5).astype(int); print(f"out-of-fold AUC {roc_auc_score(yb, oof, sample_weight=W):.4f} | 1 - q alone {roc_auc_score(yb, X[:, [NAMES[i] for i in USE].index('q')], sample_weight=W) if 'q' not in DROP else float('nan'):.4f} | {time.time() - t0:.0f}s", flush=True)
    for q in (0.5, 0.7, 0.8, 0.9, 0.95): c = np.quantile(oof, q); print(f"  hit share of the rows above the {q:.2f} quantile of p: {np.average(Y[oof >= c], weights=W[oof >= c]):.4f}")
    imp = pd.Series(sum(b.feature_importance("gain") for b in B.values()), [NAMES[i] for i in USE]).sort_values(ascending=False); print("gain:", (imp / imp.sum()).round(3).head(16).to_dict())
    full = lgb.train(P, lgb.Dataset(X, Y, weight=W), num_boost_round=220); full.save_model(f"{OUT}/model.txt"); json.dump([NAMES[i] for i in USE], open(f"{OUT}/feats.json", "w")); del X
    for i, f in enumerate(files):
        z = np.load(f"{FD}/{f}"); p = B[fold[i]].predict(z["X"][:, USE], num_threads=T); np.savez(f"{OUT}/{f}", ya=z["ya"], k=z["k"], row=z["row"], p=p.astype(np.float32))
    print(f"RANKER DONE | {time.time() - t0:.0f}s", flush=True)
