"""12-20: rk_train2 + what the same curve does in the neighbouring windows (BRK = folder of brk/feat.py, BRK_T for the test).  rk_train3.py <feature dir> <label dir> <out dir> <option 0|1|2> [dropped features] [test feature dir] [test out dir]
Labels: fixed sample of rk_lab.py (seeded by the well id). Out-of-fold p for every eligible held-out row (5 folds by well) -> <out>/o<opt>/<wid>.npy;
model of all wells -> <out>/o<opt>/model.txt; test rows: prediction of the all-well model."""
import sys, os, time, json
import numpy as np, pandas as pd, lightgbm as lgb
from multiprocessing import get_context
FD, LD, OUT, O = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); DROP = set((sys.argv[5] if len(sys.argv) > 5 else "").split(",")) - {""}; TF, TO = (sys.argv[6], sys.argv[7]) if len(sys.argv) > 7 else (None, None)
src = open("/workspace/scratch/fx/rk_feat.py").read(); i0 = src.index("NAMES = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); NAMES = ns["NAMES"]; USE = [i for i, n in enumerate(NAMES) if n not in DROP]; T = 6
BC = ["f", "top", "bot", "pu", "pd", "pu2", "pd2", "cu", "cd", "cu_n", "cd_n", "first", "last", "rows", "n_kept", "nw", "fu", "fd", "gapu", "gapd"]; BU = [c for c in os.environ.get("BCOLS", "top,bot,pu,pd,cu,cd,first,last,gapu,gapd").split(",") if c]; BI = [BC.index(c) for c in BU]; BRK, BRK_T = os.environ["BRK"], os.environ.get("BRK_T")
def ext(z, f, d, idx=None):
    """table rows idx (default: all) with the window-neighbour columns of their curve"""
    ya, k, X = (z["ya"], z["k"], z["X"]) if idx is None else (z["ya"][idx], z["k"][idx], z["X"][idx]); X = X[:, USE]; q = f"{d}/{f}"
    if not BI: return X
    if not os.path.exists(q): return np.column_stack([X, np.full((len(X), len(BI)), -1, np.float32)])
    b = np.load(q); kb = b["key"][:, 0] * 1000 + b["key"][:, 1]; o = np.argsort(kb); g = ya.astype(np.int64) * 1000 + k; j = np.minimum(np.searchsorted(kb[o], g), len(o) - 1); hit = kb[o][j] == g; E = np.where(hit[:, None], b["X"][o[j]][:, BI], -1); return np.column_stack([X, E.astype(np.float32)])
P = dict(objective="cross_entropy", learning_rate=0.08, num_leaves=63, min_data_in_leaf=400, feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=T, max_bin=127, seed=1, deterministic=True, force_row_wise=True)
NR = int(os.environ.get("ROUNDS", 220))


def samp(f):
    if not os.path.exists(f"{LD}/{f}"): return np.zeros((0, len(USE) + len(BI)), np.float32), np.zeros(0, np.float32), np.zeros(0)
    z = np.load(f"{FD}/{f}"); l = np.load(f"{LD}/{f}"); i = l["i"]; y = l["y"][:, O]; ok = np.isfinite(y); i, y = i[ok], y[ok]; g = z["ya"][i].astype(np.int64) * 1000 + z["k"][i]
    if len(g) == 0: return np.zeros((0, len(USE) + len(BI)), np.float32), np.zeros(0, np.float32), np.zeros(0)
    _, inv, c = np.unique(g, return_inverse=True, return_counts=True); w = 1.0 / c[inv]; return ext(z, f, BRK, i), y, w / w.sum() * np.sqrt(len(c))


if __name__ == "__main__":
    from sklearn.metrics import roc_auc_score
    t0 = time.time(); os.makedirs(f"{OUT}/o{O}", exist_ok=True); files = sorted(f for f in os.listdir(FD) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(T) as pool: S = pool.map(samp, files, chunksize=4)
    fold = np.random.default_rng(7).permutation(len(files)) % 5; X = np.concatenate([s[0] for s in S]); Y = np.concatenate([s[1] for s in S]); W = np.concatenate([s[2] for s in S]); W = W / W.mean(); F = np.concatenate([np.full(len(s[1]), fold[i]) for i, s in enumerate(S)])
    B = {}; oof = np.zeros(len(Y))
    for f in range(5): tr = F != f; B[f] = lgb.train(P, lgb.Dataset(X[tr], Y[tr], weight=W[tr]), num_boost_round=NR); oof[~tr] = B[f].predict(X[~tr], num_threads=T)
    hs = " ".join(f"{q:.2f}:{np.average(Y[oof >= np.quantile(oof, q)], weights=W[oof >= np.quantile(oof, q)]):.4f}" for q in (0.0, 0.5, 0.75, 0.9)); print(f"option {O}: rows {len(Y)} | AUC {roc_auc_score((Y >= 0.5).astype(int), oof, sample_weight=W):.4f} | hit share above quantile {hs} | {time.time() - t0:.0f}s", flush=True)
    full = lgb.train(P, lgb.Dataset(X, Y, weight=W), num_boost_round=NR); full.save_model(f"{OUT}/o{O}/model.txt"); json.dump([NAMES[i] for i in USE] + BU, open(f"{OUT}/o{O}/feats.json", "w")); del X, S
    for i, f in enumerate(files): np.save(f"{OUT}/o{O}/{f[:-4]}.npy", B[fold[i]].predict(ext(np.load(f"{FD}/{f}"), f, BRK), num_threads=T).astype(np.float32))
    print(f"option {O}: held-out rows predicted | {time.time() - t0:.0f}s", flush=True)
    if TF:
        os.makedirs(f"{TO}/o{O}", exist_ok=True)
        for f in sorted(x for x in os.listdir(TF) if x.endswith(".npz") and ".part" not in x): np.save(f"{TO}/o{O}/{f[:-4]}.npy", full.predict(ext(np.load(f"{TF}/{f}"), f, BRK_T), num_threads=T).astype(np.float32))
        print(f"option {O}: test rows predicted | {time.time() - t0:.0f}s", flush=True)
