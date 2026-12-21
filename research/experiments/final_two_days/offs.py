"""constant sideways (ox) and vertical (oy) offset between annotation and our matched curves, per held-out well; and the gain in row hits from removing it"""
import sys; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import os, numpy as np, pandas as pd
from multiprocessing import get_context
import rowdiag as D
L, M = D.L, D.M; P = pd.read_parquet("/workspace/scratch/fx/rd/pairs.parquet", columns=["id", "ya", "k", "gi"]); S = {i: (c, z) for i, c, z in L.sol_b12()[["id", "curves", "zone"]].itertuples(index=False)}
def one(wid):
    g_ = P[P.id == wid]; f = f"/workspace/scratch/fx/rd/rows/{wid}.npz"
    if not os.path.exists(f) or len(g_) == 0: return None
    z = np.load(f); G_all = M._Parts(M._parse_curves(S[wid][0], ValueError, "gt")); zone = np.asarray(M._parse_zone(S[wid][1]), float); DX, SL, ST, CX, CY, TR = [], [], [], [], [], []; h0 = []; trees = []
    for ya, g in g_.groupby("ya"):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = G_all.window(zc)
        for k, gi in zip(g.k, g.gi):
            key = f"{int(ya)}_{int(k)}"
            if key + "_r" not in z.files or gi >= len(G): continue
            r, cx, w = z[key + "_r"].astype(int), z[key + "_cx"].astype(float), z[key + "_w"]; cy = ya + .5 + 2. * r + .4; pts = G[gi].pts; o = np.argsort(pts[:, 1], kind="stable"); y, x = pts[o, 1], pts[o, 0]
            if len(y) < 50: continue
            xi = np.interp(cy, y, x); xu = np.interp(cy + 1.5, y, x); xd = np.interp(cy - 1.5, y, x); sl = (xu - xd) / 3.0; d = xi - cx; m = (np.abs(d) <= 10) & (w <= 14) & (np.abs(sl) <= 5) & (cy > y[0]) & (cy < y[-1])
            DX.append(d[m]); SL.append(sl[m]); trees.append((G[gi].tree, np.column_stack([cx, cy])))
    if not DX or sum(map(len, DX)) < 300: return None
    d, s = np.concatenate(DX), np.concatenate(SL); A = np.column_stack([np.ones(len(d)), s]); c = np.linalg.lstsq(A, d, rcond=None)[0]; rs = d - A @ c; c = np.linalg.lstsq(A[np.abs(rs) < 3], d[np.abs(rs) < 3], rcond=None)[0]; ox, oy = float(c[0]), float(-c[1])
    n = sum(len(p) for _, p in trees); hit = lambda a, b: sum(np.isfinite(t.query(p + [a, b], distance_upper_bound=4 + 1e-9)[0]).sum() for t, p in trees) / n
    return wid, ox, oy, float(np.median(d)), hit(0, 0), hit(ox, oy), len(d)
if __name__ == "__main__":
    with get_context("fork").Pool(9) as pool: r = [x for x in pool.map(one, sorted(P.id.unique()), chunksize=2) if x]
    t = pd.DataFrame(r, columns=["id", "ox", "oy", "med", "h0", "h1", "n"]).set_index("id"); g = pd.read_parquet("/workspace/scratch/fx/dupl/wells.parquet"); t = t.join(g[["mode", "W"]]); t.to_parquet("/workspace/scratch/fx/offs.parquet"); b = pd.cut(t.W, [0, 840, 1000, 1200, 1500, 1690, 1705, 1800, 2200, 9999])
    print(len(t), "wells | ox quantiles", t.ox.quantile([.05, .25, .5, .75, .95]).round(2).tolist(), "| oy", t.oy.quantile([.05, .25, .5, .75, .95]).round(2).tolist()); print(t.groupby(["mode", b], observed=True).agg(n=("ox", "size"), ox=("ox", "median"), oy=("oy", "median"), ox_sd=("ox", "std"), oy_sd=("oy", "std"), hit=("h0", "mean"), hit_fix=("h1", "mean")).round(3).to_string()); print("row hits now", round(t.h0.mean(), 5), "with each well's own best offset", round(t.h1.mean(), 5)); print(t.assign(g=t.h1 - t.h0).sort_values("g", ascending=False).head(10).round(3).to_string())
