"""size of the largest bundle of annotated curves (linked when F(4 px) >= .6) per window, labelled wells with >= 4 annotated curves:  PARTS=.. bundle.py"""
import sys, os, math; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.sparse.csgraph import connected_components
import rowdiag as D
M = D.M; G_ = pd.read_parquet("/workspace/scratch/fx/dupl/wells.parquet"); WMAX = int(os.environ.get("WMAX", "1200")); WANT = set(G_[(G_.W < WMAX) & (G_.ng >= 4)].index)
def fm(G):
    n = len(G); F = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j: continue
            a, b = G[i].bbox, G[j].bbox
            if a[0] > b[2] + 4 or a[2] < b[0] - 4 or a[1] > b[3] + 4 or a[3] < b[1] - 4: continue
            F[i, j] = np.isfinite(G[j].tree.query(G[i].pts, distance_upper_bound=4 + 1e-9)[0]).mean()
    P, R = F, F.T
    with np.errstate(all="ignore"): H = np.where(P + R > 0, 2 * P * R / (P + R), 0)
    return H
def one(a):
    wid, cv, z, part = a; G_all = M._Parts(M._parse_curves(cv, ValueError, "gt")); zone = np.asarray(M._parse_zone(z), float); out = []
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if len(G) < 2: continue
        H = fm(G); k, l = connected_components(H >= .6, directed=False); s = np.bincount(l); m = s.argmax(); idx = np.flatnonzero(l == m); out.append((wid, part, int(ya), len(G), int(s[m]), float(np.median([np.median(G[i].pts[:, 0]) for i in idx])), float(np.mean(H[np.ix_(idx, idx)][~np.eye(len(idx), dtype=bool)])) if len(idx) > 1 else 0.0))
    return out
if __name__ == "__main__":
    J = []
    for p in os.environ["PARTS"].split(","):
        for r in pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}).itertuples():
            if r.id in WANT: J.append((r.id, r.curves, r.zone, p))
    with get_context("fork").Pool(9) as pool: r = pool.map(one, J, chunksize=2)
    pd.DataFrame([x for a in r for x in a], columns=["id", "part", "ya", "ng", "nb", "x", "tight"]).to_parquet(f"/workspace/scratch/fx/dupl/bun_{os.environ['PARTS'].replace(',', '_')}.parquet"); print(len(J), "wells")
