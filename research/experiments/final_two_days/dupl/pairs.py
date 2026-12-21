"""exact doubles among the annotated sector curves of every labelled well of the family (annotation only):  pairs.py <i/n>"""
import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd, importlib.util
from multiprocessing import get_context
sp = importlib.util.spec_from_file_location("official_metric", "/workspace/rogii/data/metric.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
S = pd.read_parquet("/workspace/scratch/fx/dupl/sector_wells.parquet"); i_, n_ = map(int, sys.argv[1].split("/"))
def one(a):
    wid, cv, zn = a; C = M._parse_curves(cv, ValueError, "gt"); z = np.asarray(M._parse_zone(zn), float); Y = np.arange(int(z[:, 1].min()), int(z[:, 3].max())); X = []
    for c in C:
        x = np.full(len(Y), np.nan)
        for piece in c:
            q = np.asarray(piece, float)
            if len(q) < 2: continue
            o = np.argsort(q[:, 1], kind="stable"); m = (Y >= q[:, 1].min()) & (Y <= q[:, 1].max()); x[m] = np.interp(Y[m], q[o, 1], q[o, 0])
        X.append(x)
    cz = [a for a in z if 735 <= a[0] <= 805 and 1075 <= a[2] <= 1135]; a0, a1 = (cz[0][0], cz[0][2]) if cz else (760, 1110); X = np.array([x for x in X if np.isfinite(x).any() and a0 <= np.nanmedian(x) <= a1]); n = len(X); out = []
    for i in range(n):
        for j in range(i + 1, n):
            ok = np.isfinite(X[i]) & np.isfinite(X[j])
            if ok.sum() > 400: d = np.abs(X[i] - X[j])[ok]; out.append((wid, n, i, j, int(ok.sum()), float((d <= .5).mean()), float((d <= 1).mean()), float((d <= 4).mean()), float(np.nanmedian(X[i])), int(np.flatnonzero(np.isfinite(X[i]))[0] + Y[0])))
    return out
if __name__ == "__main__":
    J = []
    for p, g in S.groupby("part"):
        d = pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}).set_index("id")
        for w in g.index: J.append((w, d.loc[w, "curves"], d.loc[w, "zone"]))
    J = J[i_::n_]
    with get_context("fork").Pool(8) as pool: r = pool.map(one, J, chunksize=2)
    pd.DataFrame([x for a in r for x in a], columns=["id", "n", "i", "j", "rows", "e05", "e1", "e4", "x", "y0"]).to_parquet(f"/workspace/scratch/fx/dupl/pairs_{i_}.parquet"); print(len(J), "wells")
