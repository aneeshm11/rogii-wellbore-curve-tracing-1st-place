"""annotated curves that lie on another annotated curve: per well the pairs, their share of windows, and what our candidates look like there"""
import sys, os, math; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import rowdiag as D
V, L, M = D.V, D.L, D.M


def one(a):
    wid, cv, z, part = a
    G_all = M._Parts(M._parse_curves(cv, ValueError, "gt")); zone = np.asarray(M._parse_zone(z), float); out = []
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc); n = len(G)
        if n < 1: continue
        c = 0; xs = []
        for i in range(n):
            for j in range(i + 1, n):
                a_, b_ = G[i].bbox, G[j].bbox
                if a_[0] > b_[2] + 4 or a_[2] < b_[0] - 4 or a_[1] > b_[3] + 4 or a_[3] < b_[1] - 4: continue
                p = np.isfinite(G[j].tree.query(G[i].pts, distance_upper_bound=4 + 1e-9)[0]).mean(); r = np.isfinite(G[i].tree.query(G[j].pts, distance_upper_bound=4 + 1e-9)[0]).mean()
                if p + r and 2 * p * r / (p + r) >= .9: c += 1; xs.append(round(float(np.median(G[i].pts[:, 0]))))
        out.append((wid, part, int(ya), n, c, xs[0] if xs else -1))
    return out


if __name__ == "__main__":
    T = "/workspace/rogii/data"; P = sys.argv[2:] if len(sys.argv) > 2 else None
    parts = os.environ.get("PARTS", "b12").split(","); J = []
    for p in parts:
        for r in pd.read_csv(f"{T}/train_curves_{p}.csv", dtype={"id": str}).itertuples(): J.append((r.id, r.curves, r.zone, p))
    with get_context("fork").Pool(9) as pool: r = pool.map(one, J, chunksize=2)
    d = pd.DataFrame([x for a in r for x in a], columns=["id", "part", "ya", "ng", "ndup", "x"]); d.to_parquet(f"/workspace/scratch/fx/dupl/gt_{'_'.join(parts)}.parquet")
    g = d.groupby("id").agg(nw=("ya", "size"), ng=("ng", "median"), share=("ndup", lambda s: (s > 0).mean()), mean=("ndup", "mean")); print(len(g), "wells | windows with a coinciding annotated pair (F >= 0.9):", round((d.ndup > 0).mean(), 4), "| wells with it in >= 30 % of windows:", int((g.share >= .3).sum()), "| >= 80 %:", int((g.share >= .8).sum())); print(g[g.share >= .3].sort_values("share", ascending=False).round(2).to_string())
