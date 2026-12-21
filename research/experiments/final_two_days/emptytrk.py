"""annotated curves that lie where none of our kept curves runs (window by window): loss per well, and the best left-out candidate there (its score f, its F).   emptytrk.py <out>"""
import sys, math; OUT = sys.argv[1]; sys.path.insert(0, "/workspace/scratch/fx"); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment as lsa
import fastscore as FS
src = open("/workspace/scratch/fx/lone.py").read(); i = src.index("def poly("); j = src.index("def one("); V, M = FS.V, FS.M; TAU = .35; exec(src[i:j])
def one(wid):
    c, z = FS.SOL[wid]; G_all = M._Parts(M._parse_curves(c, ValueError, "gt")); zone = np.asarray(M._parse_zone(z), float); o = []; nw = 0; wins = {int(w["ya"]): w for w in V.L.windows_of(wid, V.KM[wid])}
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        nw += 1; w = wins.get(int(ya)); P = {}
        if w is not None:
            for k in np.flatnonzero(w["prob"] >= .03):
                p = poly(w["lo"][k], w["hi"][k], ya); p = M._prepare_sampled([M._Sampled(*M._sample_curve(p))], zc) if p else None
                if p is not None: P[k] = p
        f = w["prob"] if w is not None else []; kept = [k for k in P if f[k] >= TAU]; FK = np.array([[M._pair_f(P[k], g) for g in G] for k in kept]).reshape(len(kept), len(G)); mt = set()
        if len(kept): r, q = lsa(-FK); mt = {int(b) for a, b in zip(r, q) if FK[a, b] >= .5}
        D = len(mt) + .5 * (len(G) - len(mt)) + .5 * (len(kept) - len(mt)); xr = [np.quantile(P[k].pts[:, 0], [.05, .95]) for k in kept]
        for gi, g in enumerate(G):
            if gi in mt: continue
            a, b = np.quantile(g.pts[:, 0], [.05, .95]); near = any(min(b, v) - max(a, u) > -10 for u, v in xr); best = (0., 0., -1)
            for k in P:
                if k in kept: continue
                fv = M._pair_f(P[k], g) if M._pair_f(P[k], g) > 0 else 0.
                if fv > best[0]: best = (fv, float(f[k]), int(k))
            inr = [float(f[k]) for k in P if k not in kept and min(b, np.quantile(P[k].pts[:, 0], .95)) - max(a, np.quantile(P[k].pts[:, 0], .05)) > .5 * (b - a)]
            o.append((wid, int(ya), gi, near, float(b - a), len(g.pts) / max(1., np.ptp(g.pts[:, 1])), best[0], best[1], max(inr) if inr else 0., len(G), len(kept), D, .95 / max(D + .5, .5)))
    return [x + (nw,) for x in o]
if __name__ == "__main__":
    FS.prep(); V.SPEC = {}
    with get_context("fork").Pool(9) as pool: r = pool.map(one, [w for w in FS.order(list(V.KM)) if w in FS.SOL], chunksize=2)
    d = pd.DataFrame([x for q in r for x in q], columns=["id", "ya", "g", "near", "wd", "tort", "Fbest", "fbest", "finr", "ng", "nk", "D", "val", "nw"]); d.to_parquet(OUT); N = len([w for w in V.KM if w in FS.SOL]); d["pt"] = 100 * d.val / d.nw / N; print(N, "wells | missed annotated curves", len(d), "| worth if found", round(d.pt.sum(), 3), "pt | where nothing of ours runs", int((~d.near).sum()), round(d.pt[~d.near].sum(), 3), "pt")
