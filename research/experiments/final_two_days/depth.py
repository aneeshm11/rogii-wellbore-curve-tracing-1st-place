"""spurious curves of the current full frame whose body lies outside the annotated zone: how far do they reach into it, and what are they worth?   depth.py '<spec>'"""
import sys, json, math; sys.path.insert(0, "/workspace/scratch/fx"); SPEC = json.loads(sys.argv[1]); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment as lsa
import fastscore as FS
V, M = FS.V, FS.M
def one(wid):
    wid, cur, _ = V.build(wid); c, z = FS.SOL[wid]; G_all = M._Parts(M._parse_curves(c, ValueError, "gt")); cur = [x for x in cur if x]; P_all = M._Parts(cur); zone = np.asarray(M._parse_zone(z), float); out = []; nw = 0
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        nw += 1; idx = np.flatnonzero((P_all.ymax >= zc[:, 1].min()) & (P_all.ymin <= zc[:, 3].max())) if len(cur) else []; P, pi = [], []
        for i in idx:
            q = M._prepare_sampled([P_all.curves[i]], zc)
            if q is not None: P.append(q); pi.append(i)
        F = np.array([[M._pair_f(p, g) for g in G] for p in P]) if P else np.zeros((0, len(G))); r, q = lsa(-F) if len(P) else (np.zeros(0, int), np.zeros(0, int)); ok = F[r, q] >= .5; mt = set(r[ok].tolist()); n = len(mt); D = n + .5 * (len(G) - n) + .5 * (len(P) - n); S = F[r, q][ok].sum() / D if D else 0
        for a in range(len(P)):
            if a in mt: continue
            sp = P_all.curves[pi[a]]; s = sp.pts[(sp.pts[:, 1] >= ya) & (sp.pts[:, 1] < ya + 1600)]; ins = np.zeros(len(s), bool)
            for x0, y0, x1, y1 in zc: ins |= (s[:, 0] >= x0) & (s[:, 0] <= x1)
            if len(s) < 50: continue
            med = float(np.median(s[:, 0])); mi = any(x0 <= med <= x1 for x0, _, x1, _ in zc); xs = s[ins, 0]; best = 1e9; side = 0
            for x0, _, x1, _ in zc:
                if x0 > med and (xs >= x0).any(): dd = float(np.quantile(xs[(xs >= x0) & (xs <= x1)], .999) - x0) if ((xs >= x0) & (xs <= x1)).any() else 1e9; best, side = min((best, side), (dd, 1))
                if x1 < med and (xs <= x1).any(): dd = float(x1 - np.quantile(xs[(xs >= x0) & (xs <= x1)], .001)) if ((xs >= x0) & (xs <= x1)).any() else 1e9; best, side = min((best, side), (dd, -1))
            out.append((wid, int(ya), float(ins.mean()), mi, best, side, 100 * .5 * S / max(D, .5), med))
    return [o + (nw,) for o in out]
if __name__ == "__main__":
    FS.prep(); V.SPEC = SPEC
    with get_context("fork").Pool(9) as pool: r = [x for a in pool.map(one, FS.order(list(V.KM)), chunksize=1) for x in a]
    d = pd.DataFrame(r, columns=["id", "ya", "share_in", "med_in", "depth", "side", "v", "med", "nw"]); d["v"] = d.v / d.nw / 415; d.to_parquet("/workspace/scratch/fx/depth.parquet"); print("spurious", len(d), "worth", round(d.v.sum(), 3)); o = d[~d.med_in]; print("body outside the zone:", len(o), "worth", round(o.v.sum(), 3)); b = pd.cut(o.depth, [-1, 20, 27, 33, 45, 60, 90, 150, 400, 1e10]); print(o.groupby(b, observed=True).agg(n=("v", "size"), wells=("id", "nunique"), value=("v", "sum"), share_in=("share_in", "median")).round(3).to_string()); print(o.groupby("id").agg(n=("v", "size"), v=("v", "sum"), depth=("depth", "median"), share=("share_in", "median")).sort_values("v", ascending=False).head(22).round(3).to_string())
