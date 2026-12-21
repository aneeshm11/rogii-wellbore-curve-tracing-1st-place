"""stroke-free geometry: curves whose annotated partner covers only part of them inside the window: where does the annotated piece sit, how long is it, what do the neighbouring windows say?"""
import sys, json, math; sys.path.insert(0, "/workspace/scratch/fx"); S_ = json.loads(open(sys.argv[1]).read()); OUT = sys.argv[2]; sys.argv = ["x"]; S_["K"] = 0; S_.pop("rk", None); S_.pop("th", None); S_.pop("strip", None)
import numpy as np, pandas as pd
from multiprocessing import get_context
import fastscore as FS
V, M = FS.V, FS.M; L = V.L
def one(wid):
    c, z = FS.SOL[wid]; G_all = M._Parts(M._parse_curves(c, ValueError, "gt")); zone = np.asarray(M._parse_zone(z), float); out = []; nw = 0; ws = {int(w["ya"]): w for w in L.windows_of(wid, V.KM[wid])}; yas = np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600)
    for ya in yas:
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        nw += 1
        if int(ya) not in ws: continue
        cs = L.wc_ident(ws[int(ya)], max_jump=256.0, max_gap=8, tau=0.35); P = [(q, M._prepare_sampled([M._Sampled(*M._sample_curve([np.asarray(a, float) for a in q["parts"] if len(a) >= 2]))], zc)) for q in cs]; P = [(q, p) for q, p in P if p is not None]; zy0, zy1 = zc[:, 1].min(), zc[:, 3].max(); ng, np_ = len(G), len(P)
        A = np.zeros((np_, ng)); B = np.zeros((np_, ng)); HY = {}
        for i, (q, p) in enumerate(P):
            for j, g in enumerate(G):
                a, b = p.bbox, g.bbox
                if a[0] > b[2] + 4 or a[2] < b[0] - 4 or a[1] > b[3] + 4 or a[3] < b[1] - 4: continue
                h = np.isfinite(g.tree.query(p.pts, distance_upper_bound=4 + 1e-9)[0]); A[i, j] = h.mean()
                if h.any(): B[i, j] = np.isfinite(p.tree.query(g.pts, distance_upper_bound=4 + 1e-9)[0]).mean(); HY[i, j] = np.quantile(p.pts[h, 1], [.02, .98])
        for i in range(np_):
            if not np_ or not ng: continue
            j = int(np.argmax(np.where(A[i] + B[i] > 0, 2 * A[i] * B[i] / np.maximum(A[i] + B[i], 1e-9), 0)))
            if B[i, j] < .34: continue
            gy, py = G[j].pts[:, 1], P[i][1].pts[:, 1]; out.append((wid, int(ya), int(P[i][0]["k"]), float(P[i][0]["s"]), float(A[i, j]), float(B[i, j]), float(gy.min() - zy0), float(zy1 - gy.max()), float(gy.max() - gy.min()), float(py.min() - zy0), float(zy1 - py.max()), float(np.median(P[i][1].pts[:, 0])), float(zy1 - zy0), ng, np_, int(ya == yas[0]), int(ya == yas[-1])))
    return [o + (nw,) for o in out]
if __name__ == "__main__":
    FS.prep(); V.SPEC = S_; ids = FS.order(list(V.KM))
    with get_context("fork").Pool(9) as pool: r = pool.map(one, ids, chunksize=1)
    d = pd.DataFrame([x for a in r for x in a], columns=["id", "ya", "k", "f", "P", "R", "gtop", "gbot", "gspan", "ptop", "pbot", "px", "wh", "ng", "np", "first", "last", "nw"]); d["pt"] = 100 / ((d.ng + d.np) / 2) / d.nw / 415; d.to_parquet(OUT); print(len(d), "pairs")
