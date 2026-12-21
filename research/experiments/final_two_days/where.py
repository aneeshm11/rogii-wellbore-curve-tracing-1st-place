"""loss ledger of a variant on held-out (official matching): pairs, missed, spurious, mean F / P / R of pairs.   where.py '<json list of specs>'"""
import sys, json, math, time; sys.path.insert(0, "/workspace/scratch/fx"); S_ = json.loads(sys.argv[1]); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import fastscore as FS
from scipy.optimize import linear_sum_assignment as lsa
V, M = FS.V, FS.M


def one(wid):
    wid, cur, _ = V.build(wid); c, z = FS.SOL[wid]; G_all, P_all = M._Parts(M._parse_curves(c, ValueError, "gt")), M._Parts([x for x in cur if x]); zone = np.asarray(M._parse_zone(z), float); out = []
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        P = P_all.window(zc); ng, np_ = len(G), len(P); F = np.zeros((np_, ng)); A = np.zeros((np_, ng)); B = np.zeros((np_, ng))
        for i in range(np_):
            for j in range(ng):
                a, b = P[i].bbox, G[j].bbox
                if a[0] > b[2] + 4 or a[2] < b[0] - 4 or a[1] > b[3] + 4 or a[3] < b[1] - 4: continue
                pr = np.isfinite(G[j].tree.query(P[i].pts, distance_upper_bound=4 + 1e-9)[0]).mean()
                if 2 * pr / (pr + 1) < 0.5: continue
                rc = np.isfinite(P[i].tree.query(G[j].pts, distance_upper_bound=4 + 1e-9)[0]).mean(); A[i, j], B[i, j] = pr, rc; F[i, j] = 2 * pr * rc / (pr + rc) if pr + rc else 0
        Fm = np.where(F >= 0.5, F, 0); r, q = lsa(-Fm) if np_ else (np.zeros(0, int), np.zeros(0, int)); ok = Fm[r, q] >= 0.5; n = int(ok.sum()); D = n + 0.5 * (ng - n) + 0.5 * (np_ - n); out.append((Fm[r, q][ok].sum() / D if D else 0, n, ng - n, np_ - n, 0.5 * (ng - n) / D, 0.5 * (np_ - n) / D, (1 - A[r, q][ok]).sum() / 2 / D, (1 - B[r, q][ok]).sum() / 2 / D))
    return np.mean(out, 0), np.sum(out, 0)[1:4]


if __name__ == "__main__":
    FS.prep()
    for s in S_:
        t0 = time.time(); V.SPEC = s
        with get_context("fork").Pool(9) as pool: r = pool.map(one, FS.order(list(V.KM)), chunksize=1)
        a = np.mean([x[0] for x in r], 0); b = np.sum([x[1] for x in r], 0); print(f"{s['tag']}: S {a[0]:.4f} | pairs {int(b[0])} missed {int(b[1])} spurious {int(b[2])} | loss in points: missed {100 * a[4]:.2f} spurious {100 * a[5]:.2f} precision in pairs {100 * a[6]:.2f} recall in pairs {100 * a[7]:.2f} | {time.time() - t0:.0f}s", flush=True)
