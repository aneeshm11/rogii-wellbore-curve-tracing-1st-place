"""where the precision loss of matched pairs sits in a variant: by stroke share (points / distinct points) and by precision level; sample of wells.   ploss.py '<spec>' <i/n>"""
import sys, json, math, time; sys.path.insert(0, "/workspace/scratch/fx"); S_ = json.loads(sys.argv[1]); SH = sys.argv[2]; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import fastscore as FS
from scipy.optimize import linear_sum_assignment as lsa
V, M = FS.V, FS.M


def one(wid):
    wid, cur, _ = V.build(wid); c, z = FS.SOL[wid]; G_all, P_all = M._Parts(M._parse_curves(c, ValueError, "gt")), M._Parts([x for x in cur if x]); zone = np.asarray(M._parse_zone(z), float); out = []; nw = 0; rows = []
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        nw += 1; P = P_all.window(zc); ng, np_ = len(G), len(P)
        if not np_: continue
        F = np.zeros((np_, ng)); A = np.zeros((np_, ng)); B = np.zeros((np_, ng)); U = []
        for i in range(np_): u, ix = np.unique(np.rint(P[i].pts).astype(np.int64) @ np.array([1, 10 ** 7]), return_index=True); U.append((len(P[i].pts) / len(u), P[i].pts[ix]))
        for i in range(np_):
            for j in range(ng):
                a, b = P[i].bbox, G[j].bbox
                if a[0] > b[2] + 4 or a[2] < b[0] - 4 or a[1] > b[3] + 4 or a[3] < b[1] - 4: continue
                pr = np.isfinite(G[j].tree.query(P[i].pts, distance_upper_bound=4 + 1e-9)[0]).mean()
                if 2 * pr / (pr + 1) < 0.5: continue
                rc = np.isfinite(P[i].tree.query(G[j].pts, distance_upper_bound=4 + 1e-9)[0]).mean(); A[i, j], B[i, j] = pr, rc; F[i, j] = 2 * pr * rc / (pr + rc) if pr + rc else 0
        Fm = np.where(F >= 0.5, F, 0); r, q = lsa(-Fm); ok = Fm[r, q] >= 0.5; n = int(ok.sum()); D = n + 0.5 * (ng - n) + 0.5 * (np_ - n)
        for i, j in zip(r[ok], q[ok]): base = np.isfinite(G[j].tree.query(U[i][1], distance_upper_bound=4 + 1e-9)[0]).mean(); rows.append([ya, U[i][0], A[i, j], base, B[i, j], (1 - A[i, j]) / 2 / D, len(U[i][1])])
    return [(wid, *r, nw) for r in rows]


if __name__ == "__main__":
    FS.prep(); t0 = time.time(); i, n = map(int, SH.split("/")); ids = sorted(V.KM)[i::n]; V.SPEC = S_
    with get_context("fork").Pool(9) as pool: r = pool.map(one, FS.order(ids), chunksize=1)
    d = pd.DataFrame([x for a in r for x in a], columns=["id", "ya", "mult", "P", "base", "R", "w", "nd", "nw"]); d["pt"] = 100 * d.w / d.nw / len(ids); d.to_parquet(f"/workspace/scratch/fx/ploss_{i}.parquet"); print(f"{len(ids)} wells, {len(d)} pairs | {time.time() - t0:.0f}s")
