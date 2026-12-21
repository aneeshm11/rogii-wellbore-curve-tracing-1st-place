"""style signature of every annotated sector curve from 8 sampled blocks of rows, all labelled wells of the family:  style2.py <i/n> [ids file]"""
import sys; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/fx/dupl")
import numpy as np, pandas as pd
from multiprocessing import get_context
from lib import store
import style as T
NB, LB, ISO = 10, 1600, 4
def sig(wid, Y, X, blocks=NB):
    n = len(X); st = store.open_store(wid); cnt = np.zeros((n, 10), int); A = np.zeros(n, int); L = len(Y); starts = np.unique(np.linspace(0, max(0, L - LB), blocks).astype(int)) if L > LB * blocks else np.arange(0, L, LB)
    F = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            ok = np.isfinite(X[i]) & np.isfinite(X[j]); F[i, j] = F[j, i] = (np.abs(X[i] - X[j])[ok] <= 1).mean() if ok.sum() > 300 else 0
    for s0 in starts:
        s = slice(s0, min(L, s0 + LB)); im = T.cls(st.rows(int(Y[s.start]), int(Y[s.stop - 1]) + 1)[:, :, :3]); xs = X[:, s]
        for i in range(n):
            o = np.isfinite(xs[i]).copy()
            for j in range(n):
                if j != i and F[i, j] <= .9: o &= ~(np.abs(xs[j] - xs[i]) <= ISO)
            r = np.flatnonzero(o); r = r[r < im.shape[0]]; A[i] += len(r)
            if len(r) == 0: continue
            xx = np.rint(xs[i, r]).astype(int); best = np.zeros(len(r), int)
            for dx in (1, -1, 0): v = im[r, np.clip(xx + dx, 0, im.shape[1] - 1)]; best = np.where(v >= 2, v, np.where(best >= 2, best, np.maximum(best, v)))
            cnt[i] += np.bincount(best, minlength=10)
    st.close(); return cnt, A, F
def one(wid):
    try: Y, X = T.paths(wid); cnt, A, F = sig(wid, Y, X)
    except Exception as e: return [(wid, -1, 0) + (0.0,) * 10 + (0.0,)]
    return [(wid, i, int(A[i])) + tuple((cnt[i] / max(1, A[i])).round(3).tolist()) + (float(F[i].max()) if len(F) > 1 else 0.0,) for i in range(len(X))]
if __name__ == "__main__":
    i_, n_ = map(int, sys.argv[1].split("/")); ids = sorted(pd.read_parquet("/workspace/scratch/fx/dupl/sector_wells2.parquet").index)[i_::n_]
    with get_context("fork").Pool(9) as pool: r = pool.map(one, ids, chunksize=1)
    pd.DataFrame([x for a in r for x in a], columns=["id", "c", "alone"] + T.NAMES + ["twin"]).to_parquet(f"/workspace/scratch/fx/dupl/sig_{i_}.parquet"); print(len(ids), "wells")
