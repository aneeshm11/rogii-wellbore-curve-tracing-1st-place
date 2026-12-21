"""kept curves by the length they have inside the zone of a window: share matched and value of keeping them;  and annotated curves by their length: share found   (stroke-free frame)"""
import sys, json, math; sys.path.insert(0, "/workspace/scratch/fx"); SPEC = json.loads(sys.argv[1]); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment as lsa
import fastscore as FS
V, M = FS.V, FS.M
def one(wid):
    wid, cur, _ = V.build(wid); c, z = FS.SOL[wid]; G_all = M._Parts(M._parse_curves(c, ValueError, "gt")); cur = [x for x in cur if x]; P_all = M._Parts(cur); zone = np.asarray(M._parse_zone(z), float); o1, o2 = [], []; nw = 0
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        nw += 1; P = P_all.window(zc) if len(cur) else []; F = np.array([[M._pair_f(p, g) for g in G] for p in P]) if P else np.zeros((0, len(G))); r, q = lsa(-F) if len(P) else (np.zeros(0, int), np.zeros(0, int)); ok = F[r, q] >= .5 if len(P) else np.zeros(0, bool); mt = {int(a): int(b) for a, b in zip(r[ok], q[ok])}; n = len(mt); D = max(.5, n + .5 * (len(G) - n) + .5 * (len(P) - n)); S = sum(F[a, b] for a, b in mt.items()) / D
        for a, p in enumerate(P): ff = F[a, mt[a]] if a in mt else 0.; o1.append((wid, ya, len(p.pts), float(np.ptp(p.pts[:, 1])), a in mt, 100 / (D * 415) * ((ff - .5 * S) if a in mt else -.5 * S), float(p.pts[:, 1].min() - ya), float(ya + 1600 - p.pts[:, 1].max())))
        for b, g in enumerate(G): o2.append((wid, ya, len(g.pts), b in set(mt.values()), 100 * .5 / (D * 415)))
    return [x + (nw,) for x in o1], [x + (nw,) for x in o2]
if __name__ == "__main__":
    FS.prep(); V.SPEC = SPEC
    with get_context("fork").Pool(9) as pool: r = pool.map(one, FS.order(list(V.KM)), chunksize=1)
    a = pd.DataFrame([x for q, _ in r for x in q], columns=["id", "ya", "n", "yr", "hit", "v", "top", "bot", "nw"]); b = pd.DataFrame([x for _, q in r for x in q], columns=["id", "ya", "n", "hit", "lo", "nw"]); a["v"] /= a.nw; b["lo"] /= b.nw; a.to_parquet("/workspace/scratch/fx/short_p.parquet"); bins = [49, 60, 75, 100, 150, 250, 400, 800, 1200, 1e9]
    print("our curves by length in the window"); print(a.groupby(pd.cut(a.n, bins), observed=True).agg(n=("hit", "size"), hit=("hit", "mean"), value=("v", "sum")).round(3).to_string()); print("annotated curves by length in the window"); print(b.assign(m=b.lo * ~b.hit).groupby(pd.cut(b.n, bins), observed=True).agg(n=("hit", "size"), found=("hit", "mean"), missed_pt=("m", "sum")).round(3).to_string())
