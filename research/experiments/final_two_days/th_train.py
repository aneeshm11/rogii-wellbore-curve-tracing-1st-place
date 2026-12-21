"""ranker of thin rows on curves without sideways rows: out-of-fold p per row (5 folds by well), model of all wells, test predictions.
  th_train.py <val features> <out> [<test features> <test out>]"""
import sys, os, time, json, zlib, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
FD, OUT = sys.argv[1:3]; TF, TO = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else (None, None); t0 = time.time(); os.makedirs(OUT, exist_ok=True); T = 9
src = open("/workspace/scratch/fx/th_feat.py").read(); i0 = src.index("NAMES = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); USE = [i for i, n in enumerate(ns["NAMES"]) if n not in ("q_sd",)]
P = dict(objective="cross_entropy", learning_rate=0.06, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.6, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=T, max_bin=127, seed=1, deterministic=True, force_row_wise=True); NR = 200
fs = sorted(f for f in os.listdir(FD) if f.endswith(".npz") and ".part" not in f); XX, YY, WW, FF, GG = [], [], [], [], []; fold = np.random.default_rng(7).permutation(len(fs)) % 5
for i, f in enumerate(fs):
    z = np.load(f"{FD}/{f}"); y = z["y"]; g = z["ya"].astype(np.int64) * 1000 + z["k"]; ok = np.isfinite(y); r = np.random.default_rng(zlib.crc32(f.encode())).random(len(y)); r[~ok] = 9; o = np.lexsort((r, g)); gs = g[o]; st = np.r_[True, gs[1:] != gs[:-1]]; pos = np.arange(len(o)) - np.maximum.accumulate(np.where(st, np.arange(len(o)), 0)); s = o[(pos < 64) & (r[o] < 9)]
    if len(s) == 0: continue
    _, inv, c = np.unique(g[s], return_inverse=True, return_counts=True); m = np.bincount(inv, y[s]) / c; w = (1 + 4 * m * (1 - m))[inv] / c[inv]; XX.append(z["X"][s][:, USE]); YY.append(y[s]); WW.append(w / len(c) * np.sqrt(len(c))); FF.append(np.full(len(s), fold[i])); GG.append(g[s] + i * 10 ** 10)
X, Y, W, F, G = map(np.concatenate, (XX, YY, WW, FF, GG)); W = W / W.mean(); B = {}; p = np.zeros(len(Y))
for f in range(5): tr = F != f; B[f] = lgb.train(P, lgb.Dataset(X[tr], Y[tr], weight=W[tr]), NR); p[~tr] = B[f].predict(X[~tr], num_threads=T)
u, inv, c = np.unique(G, return_inverse=True, return_counts=True); rk = np.zeros(len(p)); o = np.lexsort((p, inv)); rk[o] = (np.arange(len(p)) - np.repeat(np.cumsum(c) - c, c)) / np.repeat(c, c); cm = np.bincount(inv, Y) / c
print(f"curves {len(u)}, rows {len(Y)} | hit share {np.mean(cm):.4f} | AUC {roc_auc_score((Y >= 0.5).astype(int), p, sample_weight=W):.4f} | mean hit share of every curve's best quarter {np.mean(np.bincount(inv[rk >= 0.75], Y[rk >= 0.75], minlength=len(u)) / np.maximum(1, np.bincount(inv[rk >= 0.75], minlength=len(u)))):.4f} | {time.time() - t0:.0f}s", flush=True)
full = lgb.train(P, lgb.Dataset(X, Y, weight=W), NR); full.save_model(f"{OUT}/model.txt"); imp = full.feature_importance("gain"); o = np.argsort(-imp)[:8]; print("main inputs:", {ns["NAMES"][USE[j]]: round(float(imp[j] / imp.sum()), 3) for j in o})
for i, f in enumerate(fs): np.save(f"{OUT}/{f[:-4]}.npy", B[fold[i]].predict(np.load(f"{FD}/{f}")["X"][:, USE], num_threads=T).astype(np.float32))
if TF:
    os.makedirs(TO, exist_ok=True)
    for f in sorted(x for x in os.listdir(TF) if x.endswith(".npz") and ".part" not in x): np.save(f"{TO}/{f[:-4]}.npy", full.predict(np.load(f"{TF}/{f}")["X"][:, USE], num_threads=T).astype(np.float32))
print(f"done {time.time() - t0:.0f}s")
