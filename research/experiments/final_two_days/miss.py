"""matched pairs of the present stroke-free path: where are the annotated points that stay farther than 4 px from it?   miss.py '<spec>'"""
import sys, json, math; sys.path.insert(0, "/workspace/scratch/fx"); SPEC = json.loads(sys.argv[1]); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment as lsa
import fastscore as FS
V, M = FS.V, FS.M
def one(wid):
    wid, cur, _ = V.build(wid); c, z = FS.SOL[wid]; G_all = M._Parts(M._parse_curves(c, ValueError, "gt")); cur = [x for x in cur if x]; P_all = M._Parts(cur); zone = np.asarray(M._parse_zone(z), float); o = []; nw = 0; Pm = Rm = npair = 0.
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        nw += 1; P = P_all.window(zc) if len(cur) else []
        if not P: continue
        F = np.array([[M._pair_f(p, g) for g in G] for p in P]); r, q = lsa(-F)
        for a, b in zip(r, q):
            if F[a, b] < .5: continue
            p, g = P[a].pts, G[b].pts; t = cKDTree(p); d, _ = t.query(g); d2, _ = cKDTree(g).query(p); m = d > 4.; npair += 1; Pm += (d2 <= 4).mean(); Rm += (~m).mean(); n = len(g)
            if not m.any(): continue
            k = np.arange(n); a0 = np.clip(k - 3, 0, n - 1); a1 = np.clip(k + 3, 0, n - 1); dx = np.abs(g[a1, 0] - g[a0, 0]); dy = np.abs(g[a1, 1] - g[a0, 1]); flat = dx > 2 * dy; rows = np.unique(np.rint(p[:, 1]).astype(int)); gy = np.rint(g[:, 1]).astype(int); i = np.clip(np.searchsorted(rows, gy), 0, len(rows) - 1); cov = (np.abs(rows[i] - gy) <= 2) | (np.abs(rows[np.maximum(i - 1, 0)] - gy) <= 2)
            for f_ in (0, 1):
                for cv in (0, 1):
                    s = m & (flat == bool(f_)) & (cov == bool(cv)); h = np.histogram(d[s], [4, 6, 8, 12, 16, 24, 48, 1e9])[0]
                    for j, v in enumerate(h):
                        if v: o.append((f_, cv, j, v / n))
    return wid, nw, npair, Pm, Rm, o
if __name__ == "__main__":
    FS.prep(); V.SPEC = SPEC
    with get_context("fork").Pool(9) as pool: r = pool.map(one, FS.order([w for w in V.KM if w in FS.SOL]), chunksize=1)
    N = len(r); T = np.zeros((2, 2, 7)); pr = np.zeros(3)
    for _, nw, npair, Pm, Rm, o in r:
        pr += [npair, Pm, Rm]
        for f_, cv, j, v in o: T[f_, cv, j] += 100 * .5 * v / (nw * 4.2) / N
    print("pairs", int(pr[0]), "mean P", round(pr[1] / pr[0], 4), "mean R", round(pr[2] / pr[0], 4)); L = ["4-6", "6-8", "8-12", "12-16", "16-24", "24-48", ">48"]
    print("first-order loss in points by distance of the missed annotated points (px)"); print(pd.DataFrame([[f"{'flat (swing)' if f_ else 'steep'} / {'our curve is in these rows' if cv else 'our curve has no row there'}"] + list(T[f_, cv].round(3)) + [T[f_, cv].sum().round(3)] for f_ in (0, 1) for cv in (1, 0)], columns=["where"] + L + ["sum"]).to_string()); print("total", T.sum().round(3))
