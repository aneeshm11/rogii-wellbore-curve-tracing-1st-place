"""annotated points of matched curves that the present curve (with its accepted fills) does not reach: are they reached by the matched path of a source model, by ANY OTHER candidate of a source model,
by a dropped candidate of the fusion, by another kept curve, or by nothing?   cover.py   (held-out)"""
import sys, os, json; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import variants_g1 as V, alt_var as A
from lib import infer
L = V.L; M = L.official(); X = "/workspace/scratch/fx"; F_ = "/workspace/scratch/fs"; SRC = [f"{F_}/s52a_1/val_{i}" for i in range(6)] + [os.environ.get("I02", f"{F_}/i02_v")] + [f"{F_}/s24_fuse5g/val_{i}" for i in range(5)]; SRC = [s for s in SRC if os.path.isdir(s)]
P_ = pd.read_parquet(f"{X}/rd/pairs.parquet", columns=["id", "ya", "k", "gi", "n_g"]); S = {i: (c, z) for i, c, z in L.sol_b12()[["id", "curves", "zone"]].itertuples(index=False)}
def cov(lo, hi, r, x, tol=4.0):
    out = np.zeros(len(r), bool); R = len(lo)
    for d in (-2, -1, 0, 1, 2): q = np.clip(r + d, 0, R - 1); out |= (lo[q] >= 0) & (x >= 2 * lo[q] - tol) & (x <= 2 * hi[q] + 1 + tol)
    return out
def one(wid):
    g_ = P_[P_.id == wid]
    if len(g_) == 0: return np.zeros(8), 0
    C = A.alt_load(wid); ws = {int(w["ya"]): w for w in L.windows_of(wid, V.KM[wid])}; nw = len(ws); G_all = M._Parts(M._parse_curves(S[wid][0], ValueError, "gt")); zone = np.asarray(M._parse_zone(S[wid][1]), float); src = []
    for d in SRC: p = f"{d}/{wid}.npz"; src.append({int(w["ya"]): w for w in infer.load_dump(p)} if os.path.exists(p) else {})
    acc = f"{X}/alt_accr/{wid}.npy"; AC = {}
    if os.path.exists(acc):
        for ya, k, j, x, y in np.load(acc).tolist(): AC.setdefault((int(ya), int(k)), []).append((int(j), int(x), int(y)))
    t = np.zeros(8)
    for ya, g in g_.groupby("ya"):
        w = ws[int(ya)]; R = w["lo"].shape[1]; zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = G_all.window(zc); kp = np.flatnonzero(w["prob"] >= .35); dr = np.flatnonzero((w["prob"] < .35) & (w["prob"] >= .02))
        for r_ in g.itertuples():
            k = int(r_.k); p = G[int(r_.gi)].pts; gr = np.clip(((p[:, 1] - ya) / 2).astype(int), 0, R - 1); x = p[:, 0]; m = ~cov(w["lo"][k].astype(int), w["hi"][k].astype(int), gr, x); i = C["idx"].get((int(ya), k)); u = 100 * .5 / (415 * nw * max(1, r_.n_g)) / len(p)
            if i is not None:
                for j, a, b in AC.get((int(ya), k), []):
                    lf = np.full(R, -1); hf = np.full(R, -1); s = slice(a, b); lf[s] = C["lo"][i][j][:R][s]; hf[s] = C["hi"][i][j][:R][s]; m &= ~cov(lf, hf, gr, x)
            t[0] += u * m.sum()
            if not m.any(): continue
            q = np.flatnonzero(m); gq, xq = gr[q], x[q]; left = np.ones(len(q), bool)
            c = np.zeros(len(q), bool)
            if i is not None:
                for j in range(C["lo"].shape[1]): c |= cov(C["lo"][i][j][:R].astype(int), C["hi"][i][j][:R].astype(int), gq, xq)
            t[1] += u * (left & c).sum(); left &= ~c; c = np.zeros(len(q), bool)
            for s_ in src:
                o = s_.get(int(ya))
                if o is None or o["lo"].shape[1] != R: continue
                for kk in range(len(o["prob"])): c |= cov(o["lo"][kk].astype(int), o["hi"][kk].astype(int), gq, xq)
            t[2] += u * (left & c).sum(); left &= ~c; c = np.zeros(len(q), bool)
            for kk in dr: c |= cov(w["lo"][kk].astype(int), w["hi"][kk].astype(int), gq, xq)
            t[3] += u * (left & c).sum(); left &= ~c; t[4] += u * left.sum(); near = np.zeros(len(q), bool)
            for tol in (12,): near = cov(w["lo"][k].astype(int), w["hi"][k].astype(int), gq, xq, 12.0)
            t[5] += u * (left & near).sum()
    return t, 1
if __name__ == "__main__":
    print("sources:", len(SRC)); 
    with get_context("fork").Pool(9) as pool: r = pool.map(one, sorted(V.KM), chunksize=2)
    t = np.sum([x[0] for x in r], 0); print(f"recall still missing in matched curves {t[0]:.3f} pt | reached by the matched path of a model (selector said no) {t[1]:.3f} | by another candidate of a model {t[2]:.3f} | by a dropped fused candidate {t[3]:.3f} | by nothing {t[4]:.3f} (of it within 12 px of our own path {t[5]:.3f})")
