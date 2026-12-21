"""largest bundle of our own candidates per window (paths within 3 px on common rows):  pbun.py <val|test>  -> fx/dupl/pbun_<kind>.parquet: id, ya, kept curves, kept in the bundle, scores of the bundle's candidates, x"""
import sys, os; KIND = sys.argv[1]; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.sparse.csgraph import connected_components
if KIND == "val":
    import alt_var; import variants_g1 as V
else:
    import build_test as B; V = B.V
L = V.L if hasattr(V, "L") else None
def one(wid):
    out = []
    for w in L.windows_of(wid, V.KM[wid]):
        s = np.asarray(w["prob"], float); i = np.flatnonzero(s >= .02)
        if len(i) < 1: out.append((wid, int(w["ya"]), 0, 0, [], 0.0)); continue
        x = np.where(w["lo"][i] >= 0, w["lo"][i].astype(float) + w["hi"][i], np.nan); n = len(i); A = np.zeros((n, n), bool)
        for a in range(n):
            for b in range(a + 1, n):
                ok = np.isfinite(x[a]) & np.isfinite(x[b])
                if ok.sum() >= 100 and (np.abs(x[a] - x[b])[ok] <= 3.0).mean() >= .5: A[a, b] = A[b, a] = True
        k, l = connected_components(A, directed=False); kept = s[i] >= .35; sz = [int(((l == c) & kept).sum()) for c in range(k)]; c = int(np.argmax([sz[c] * 100 + s[i][l == c].sum() for c in range(k)])); f = np.sort(s[i][l == c])[::-1]
        with np.errstate(all="ignore"): out.append((wid, int(w["ya"]), int(kept.sum()), sz[c], f.round(3).tolist(), float(np.nanmedian(x[l == c]))))
    return out
if __name__ == "__main__":
    W = {}; J = sorted(V.KM); 
    with get_context("fork").Pool(9) as pool: r = pool.map(one, J, chunksize=4)
    pd.DataFrame([x for a in r for x in a], columns=["id", "ya", "kept", "kb", "f", "x"]).to_parquet(f"/workspace/scratch/fx/dupl/pbun_{KIND}.parquet"); print(KIND, len(J), "wells")
