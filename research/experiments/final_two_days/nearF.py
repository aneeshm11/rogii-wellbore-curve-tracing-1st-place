"""near misses in the CURRENT full frame with strokes: every kept but unmatched curve with its best unmatched annotated partner: P, R, F, rows covered.   nearF.py '<spec json>' <out parquet>"""
import sys, json, math, time; sys.path.insert(0, "/workspace/scratch/fx"); S_ = json.loads(sys.argv[1]); OUT = sys.argv[2]; SHI, SHN = map(int, sys.argv[3].split("/")); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import fastscore as FS
from scipy.optimize import linear_sum_assignment as lsa
V, M = FS.V, FS.M
def one(wid):
    wid, cur, _ = V.build(wid); c, z = FS.SOL[wid]; G_all, P_all = M._Parts(M._parse_curves(c, ValueError, "gt")), M._Parts([x for x in cur if x]); zone = np.asarray(M._parse_zone(z), float); out = []; nw = 0
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        nw += 1; P = P_all.window(zc); ng, np_ = len(G), len(P); F = np.zeros((np_, ng)); A = np.zeros((np_, ng)); B = np.zeros((np_, ng))
        for i in range(np_):
            for j in range(ng):
                a, b = P[i].bbox, G[j].bbox
                if a[0] > b[2] + 4 or a[2] < b[0] - 4 or a[1] > b[3] + 4 or a[3] < b[1] - 4: continue
                pr = np.isfinite(G[j].tree.query(P[i].pts, distance_upper_bound=4 + 1e-9)[0]).mean()
                if pr < .02: continue
                rc = np.isfinite(P[i].tree.query(G[j].pts, distance_upper_bound=4 + 1e-9)[0]).mean(); A[i, j], B[i, j] = pr, rc; F[i, j] = 2 * pr * rc / (pr + rc) if pr + rc else 0
        Fm = np.where(F >= .5, F, 0); r, q = lsa(-Fm) if np_ else (np.zeros(0, int), np.zeros(0, int)); ok = Fm[r, q] >= .5; D = ok.sum() + .5 * (ng - ok.sum()) + .5 * (np_ - ok.sum()); Sw = Fm[r, q][ok].sum() / D if D else 0; up, ug = [i for i in range(np_) if i not in set(r[ok])], [j for j in range(ng) if j not in set(q[ok])]
        if up and ug:
            X = F[np.ix_(up, ug)]; r2, q2 = lsa(-X)
            for a, b in zip(r2, q2):
                if X[a, b] >= .05: i, j = up[a], ug[b]; out.append((wid, int(ya), float(F[i, j]), float(A[i, j]), float(B[i, j]), int(len(G[j].pts)), int(len(P[i].pts)), int(D * 2), float(Sw), float(D)))
    return [o + (nw,) for o in out]
if __name__ == "__main__":
    FS.prep(); V.SPEC = S_; ids = FS.order(list(V.KM))[SHI::SHN]
    with get_context("fork").Pool(9) as pool: r = pool.map(one, ids, chunksize=1)
    d = pd.DataFrame([x for a in r for x in a], columns=["id", "ya", "bestF", "P", "R", "glen", "plen", "d2", "sw", "dw", "nw"]); d.to_parquet(OUT.replace(".parquet", f"_{SHI}.parquet")); print(len(d), "near pairs")
