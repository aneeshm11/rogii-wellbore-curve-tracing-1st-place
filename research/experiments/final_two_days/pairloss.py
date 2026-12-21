"""matched pairs of the full frame (with strokes): loss by density of the annotated curve (path length / height) and by F; P and R of each.   pairloss.py '<spec>' <out>"""
import sys, json, math; sys.path.insert(0, "/workspace/scratch/fx"); SPEC = json.loads(sys.argv[1]); OUT = sys.argv[2]; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment as lsa
import fastscore as FS
V, M = FS.V, FS.M
def one(wid):
    wid, cur, _ = V.build(wid); c, z = FS.SOL[wid]; G_all = M._Parts(M._parse_curves(c, ValueError, "gt")); cur = [x for x in cur if x]; P_all = M._Parts(cur); zone = np.asarray(M._parse_zone(z), float); o = []; nw = 0
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        nw += 1; P = P_all.window(zc) if len(cur) else []
        if not P: continue
        F = np.array([[M._pair_f(p, g) for g in G] for p in P]); r, q = lsa(-F); ok = F[r, q] >= .5; D = ok.sum() + .5 * (len(G) - ok.sum()) + .5 * (len(P) - ok.sum())
        for a, b in zip(r[ok], q[ok]):
            p, g = P[a].pts, G[b].pts; R = float((cKDTree(p).query(g, distance_upper_bound=4.000001)[0] < 5).mean()); Pr = float((cKDTree(g).query(p, distance_upper_bound=4.000001)[0] < 5).mean()); h = max(1., np.ptp(g[:, 1])); o.append((wid, int(ya), float(F[a, b]), Pr, R, len(g) / h, float(np.ptp(np.quantile(g[:, 0], [.02, .98]))), len(g), len(p), D))
    return [x + (nw,) for x in o]
if __name__ == "__main__":
    FS.prep(); V.SPEC = SPEC
    with get_context("fork").Pool(9) as pool: r = pool.map(one, FS.order([w for w in V.KM if w in FS.SOL]), chunksize=1)
    d = pd.DataFrame([x for q in r for x in q], columns=["id", "ya", "F", "P", "R", "tort", "wd", "ng", "np", "D", "nw"]); d.to_parquet(OUT); N = 415; d["pt"] = 100 * (1 - d.F) / d.D / d.nw / N; d["w"] = 100 / d.D / d.nw / N
    b = [0, 1.02, 1.1, 1.3, 1.6, 2, 3, 5, 8, 15, 1000]; g = d.groupby(pd.cut(d.tort, b), observed=True); print(g.apply(lambda q: pd.Series(dict(n=len(q), weight=q.w.sum(), F=np.average(q.F, weights=q.w), P=np.average(q.P, weights=q.w), R=np.average(q.R, weights=q.w), loss_pt=q.pt.sum()))).round(4).to_string()); print("by F:", d.groupby(pd.cut(d.F, [.5, .6, .7, .8, .9, .95, .98, 1.01], right=False), observed=True).pt.sum().round(3).to_dict(), "total", round(d.pt.sum(), 3))
