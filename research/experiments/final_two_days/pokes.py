"""12-20: kept curves of every scored window: share of their path inside the annotated zone, and their fate (paired / spurious / idle).   pokes.py <i/n>"""
import sys, os, math, time
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); SH = sys.argv[1]; sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import rowdiag as D
V, L, M = D.V, D.L, D.M; P0 = pd.read_parquet("/workspace/scratch/fx/rd/pairs.parquet", columns=["id", "ya", "k"]); PS = {w: set(zip(g.ya.astype(int), g.k.astype(int))) for w, g in P0.groupby("id")}


def one(wid):
    zone = D.ZONE[wid]; G_all = M._Parts(D.GT[wid]); out = []; ps = PS.get(wid, set()); nw = 0
    for w in L.windows_of(wid, V.KM[wid]):
        ya = int(w["ya"]); zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        ng = len(G_all.window(zc))
        if ng == 0: continue
        nw += 1; yb = (zc[:, 1].min(), zc[:, 3].max())
        for k in np.flatnonzero(w["prob"] >= 0.35):
            lo, hi = w["lo"][k].astype(float), w["hi"][k].astype(float); r = np.flatnonzero(lo >= 0)
            if len(r) < 6: continue
            x = lo[r] + hi[r] + 0.5; y = ya + 0.9 + 2 * r; ln = np.maximum(2, 2 * (hi[r] - lo[r])); iny = (y >= yb[0]) & (y <= yb[1]); ins = np.zeros(len(r), bool)
            for x0, y0, x1, y1 in zc: ins |= (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
            a = ln[ins].sum(); b = ln[iny].sum(); st = "paired" if (ya, int(k)) in ps else ("spurious" if a >= 50 else "idle"); out.append((wid, ya, int(k), float(w["prob"][k]), st, a / max(b, 1.0), a, ng))
    return [o + (nw,) for o in out]


if __name__ == "__main__":
    t0 = time.time(); sol = L.sol_b12(); i, n = map(int, SH.split("/"))
    for w, cv, z in zip(sol.id, sol.curves, sol.zone): D.GT[w] = M._parse_curves(cv, ValueError, "gt"); D.ZONE[w] = np.asarray(M._parse_zone(z), float)
    with get_context("fork").Pool(9) as pool: r = pool.map(one, sorted(w for w in V.KM if w in D.GT)[i::n], chunksize=1)
    pd.DataFrame([x for a in r for x in a], columns=["id", "ya", "k", "f", "st", "share", "inlen", "ng", "nw"]).to_parquet(f"/workspace/scratch/fx/pokes_{i}.parquet"); print(f"{time.time() - t0:.0f}s")
