"""kept but failing curves that cover an annotated curve (recall >= 0.6): where does the annotated piece sit in the window, and what do the scores of the same curve next door say?"""
import sys, json, math; sys.path.insert(0, "/workspace/scratch/fx"); S_ = json.loads(open(sys.argv[1]).read()); OUT = sys.argv[2]; sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import fastscore as FS
from scipy.optimize import linear_sum_assignment as lsa
V, M = FS.V, FS.M
def one(wid):
    wid, cur, _ = V.build(wid); c, z = FS.SOL[wid]; G_all, P_all = M._Parts(M._parse_curves(c, ValueError, "gt")), M._Parts([x for x in cur if x]); zone = np.asarray(M._parse_zone(z), float); out = []; Gs = {}; nw = 0
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        nw += 1; P = P_all.window(zc); ng, np_ = len(G), len(P); A = np.zeros((np_, ng)); B = np.zeros((np_, ng))
        for i in range(np_):
            for j in range(ng):
                a, b = P[i].bbox, G[j].bbox
                if a[0] > b[2] + 4 or a[2] < b[0] - 4 or a[1] > b[3] + 4 or a[3] < b[1] - 4: continue
                A[i, j] = np.isfinite(G[j].tree.query(P[i].pts, distance_upper_bound=4 + 1e-9)[0]).mean()
                if A[i, j] > 0: B[i, j] = np.isfinite(P[i].tree.query(G[j].pts, distance_upper_bound=4 + 1e-9)[0]).mean()
        T = A + B; F = np.where(T > 0, 2 * A * B / np.where(T > 0, T, 1), 0.); Fm = np.where(F >= .5, F, 0); r, q = lsa(-Fm) if np_ else (np.zeros(0, int), np.zeros(0, int)); ok = Fm[r, q] >= .5; D = ok.sum() + .5 * (ng - ok.sum()) + .5 * (np_ - ok.sum())
        for i, j in [(i, j) for i in range(np_) if i not in set(r[ok]) for j in range(ng) if j not in set(q[ok]) and B[i, j] >= .34 and A[i, j] >= .01]:
            gy, py = G[j].pts[:, 1], P[i].pts[:, 1]; zy0, zy1 = zc[:, 1].min(), zc[:, 3].max(); out.append((wid, int(ya), float(A[i, j]), float(B[i, j]), float(gy.min() - zy0), float(zy1 - gy.max()), float(gy.max() - gy.min()), float(py.min() - zy0), float(zy1 - py.max()), float(np.median(P[i].pts[:, 0])), float(zy1 - zy0), float(D), ng, np_))
    return [o + (nw,) for o in out]
if __name__ == "__main__":
    FS.prep(); V.SPEC = S_; ids = FS.order(list(V.KM))
    with get_context("fork").Pool(9) as pool: r = pool.map(one, ids, chunksize=1)
    d = pd.DataFrame([x for a in r for x in a], columns=["id", "ya", "P", "R", "gtop", "gbot", "gspan", "ptop", "pbot", "px", "wh", "D", "ng", "np", "nw"]); d["pt"] = 100 * .9 / d.D / d.nw / 415; d.to_parquet(OUT); print(len(d), "pairs")
    e = d[(d.R >= .6) & (d.P < .5)]; f = lambda a, b: int(((e.gtop <= 60) == a)[(e.gbot <= 60) == b].sum())
    print("annotated piece: touches the top only", f(True, False), "| the bottom only", f(False, True), "| both", f(True, True), "| neither", f(False, False), "| worth", {k: round(v, 3) for k, v in e.groupby([e.gtop <= 60, e.gbot <= 60]).pt.sum().items()})
    print("share of the window covered by the piece:", (e.gspan / e.wh).describe().round(2).to_dict())
