"""annotated curves per zone column (track) and window for the wells with many curves:  table id, part, ya, col x0, x1, n curves whose median x lies in the column, n coinciding"""
import sys, os, math; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import rowdiag as D
M = D.M; G_ = pd.read_parquet("/workspace/scratch/fx/dupl/wells.parquet"); WANT = set(G_[(G_.W == 1700) & (G_.ng >= 4)].index)


def one(a):
    wid, cv, z, part = a
    G_all = M._Parts(M._parse_curves(cv, ValueError, "gt")); zone = np.asarray(M._parse_zone(z), float); out = []; cols = sorted({(round(a_[0]), round(a_[2])) for a_ in zone})
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        mx = np.array([np.median(g.pts[:, 0]) for g in G]); out.append((wid, part, int(ya), len(G), [(c[0], c[1], int(((mx >= c[0]) & (mx <= c[1])).sum())) for c in cols]))
    return out


if __name__ == "__main__":
    T = "/workspace/rogii/data"; J = []
    for p in os.environ["PARTS"].split(","):
        for r in pd.read_csv(f"{T}/train_curves_{p}.csv", dtype={"id": str}).itertuples():
            if r.id in WANT: J.append((r.id, r.curves, r.zone, p))
    with get_context("fork").Pool(9) as pool: r = pool.map(one, J, chunksize=2)
    rows = [(w, p, ya, n, x0, x1, k) for a in r for w, p, ya, n, c in a for x0, x1, k in c]
    pd.DataFrame(rows, columns=["id", "part", "ya", "ng", "x0", "x1", "k"]).to_parquet(f"/workspace/scratch/fx/dupl/trk_{os.environ['PARTS'].replace(',', '_')}.parquet"); print(len(J), "wells")
