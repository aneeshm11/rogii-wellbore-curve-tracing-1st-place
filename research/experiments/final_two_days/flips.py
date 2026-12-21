"""kept curve-windows whose 64-256 px joins add a large share of path:  flips.py <val|test>   -> fx/flips_<kind>.parquet (id, ya, k, score, len64, len256, jumps, single-row excursions, at edge)"""
import sys; KIND = sys.argv[1]; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
if KIND == "val": import alt_var; import variants_g1 as V
else: import build_test as B; V = B.V
L = V.L; ln = lambda c: sum(float(np.hypot(*np.diff(np.asarray(p, float), axis=0).T).sum()) for p in c["parts"])
def one(wid):
    out = []; ws = L.windows_of(wid, V.KM[wid])
    for w in ws:
        A = {c["k"]: ln(c) for c in L.wc_ident(w, max_jump=64.0, max_gap=8)}
        for c in L.wc_ident(w, max_jump=256.0, max_gap=8):
            k = c["k"]; lo, hi = w["lo"][k].astype(float), w["hi"][k].astype(float); r = np.flatnonzero(lo >= 0); l, h = 2 * lo[r] + .5, 2 * hi[r] + 1.5; gap = np.maximum(0, np.maximum(l[1:] - h[:-1], l[:-1] - h[1:])); sg = np.sign((l[1:] + h[1:]) - (l[:-1] + h[:-1])); j = np.flatnonzero((gap > 64) & (np.diff(r) <= 9)); xl, xr = l.min(), h.max()
            fl = sum(1 for a, b in zip(j[:-1], j[1:]) if b - a <= 2 and sg[a] != sg[b]); inn = sum(1 for a in j if min(h[a], h[a + 1]) - xl > .12 * (xr - xl) and xr - max(l[a], l[a + 1]) > .12 * (xr - xl)) if len(j) else 0
            if len(j): out.append((wid, int(w["ya"]), int(k), float(w["prob"][k]), A.get(k, 0.0), ln(c), len(j), int((gap[j] <= 256).sum()), fl, inn, len(ws), len(r)))
    return out
if __name__ == "__main__":
    with get_context("fork").Pool(9) as pool: r = pool.map(one, sorted(V.KM), chunksize=2)
    d = pd.DataFrame([x for a in r for x in a], columns=["id", "ya", "k", "s", "len64", "len256", "nj", "nj256", "flips", "inner", "nw", "rows"]); d["ratio"] = d.len256 / d.len64.clip(lower=1); d.to_parquet(f"/workspace/scratch/fx/flips_{KIND}.parquet"); print(KIND, "curve-windows with a jump > 64:", len(d), "| ratio > 1.2 / 1.3 / 1.5 / 2:", [int((d.ratio > c).sum()) for c in (1.2, 1.3, 1.5, 2)], "in wells", [d[d.ratio > c].id.nunique() for c in (1.2, 1.3, 1.5, 2)])
