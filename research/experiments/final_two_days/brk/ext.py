"""kept curve reaches the border, nothing kept next door: is an annotated curve there for >= 50 px?  by presence in the 16 margin rows, own score, score of the best candidate next door.   ext.py <val|test>"""
import sys, math; KIND = sys.argv[1]; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
if KIND == "test": sys.path.insert(0, "/workspace/scratch/diag/L1_metric"); import build_test as BT; V = BT.V
else: import variants_g1 as V
L = V.L; M = L.official(); S = {i: (c, z) for i, c, z in L.sol_b12()[["id", "curves", "zone"]].itertuples(index=False)} if KIND == "val" else {}
def ov(a, b): return max(0.0, max(a[0] - b[1], b[0] - a[1]))
def one(wid):
    ws = sorted(L.windows_of(wid, V.KM[wid]), key=lambda w: int(w["ya"])); out = []; nw = len(ws)
    if KIND == "val": G_all = M._Parts(M._parse_curves(S[wid][0], ValueError, "gt")); zone = np.asarray(M._parse_zone(S[wid][1]), float)
    for i in range(nw - 1):
        if int(ws[i + 1]["ya"]) != int(ws[i]["ya"]) + 1600: continue
        for side in (0, 1):                                                                      # 1: curve above, missing below; 0: curve below, missing above
            A, B = (ws[i], ws[i + 1]) if side else (ws[i + 1], ws[i]); yo = int(B["ya"]); RA, RB = A["lo"].shape[1], B["lo"].shape[1]; kb = []; G = None
            if RA < 800 and side: continue
            eB = []
            for k in np.flatnonzero(B["prob"] >= .02):
                r = np.arange(0, 8) if side else np.arange(RB - 8, RB); m = B["lo"][k][r] >= 0
                if m.any(): q = r[m][0 if side else -1]; eB.append((float(B["prob"][k]), (2. * B["lo"][k][q], 2. * B["hi"][k][q] + 1), int(k)))
            for k in np.flatnonzero(A["prob"] >= .35):
                lo, hi = A["lo"][k].astype(float), A["hi"][k].astype(float); r = np.arange(RA - 3, RA) if side else np.arange(0, 3); m = lo[r] >= 0
                if not m.any(): continue
                q = r[m][-1 if side else 0]; x = (2 * lo[q], 2 * hi[q] + 1); pl, ph = A["plo"][k].astype(float), A["phi"][k].astype(float); mg = pl[16:] if side else pl[:16][::-1]; mh = ph[16:] if side else ph[:16][::-1]; pres = mg >= 0; far = int(pres[10:].sum()); xe = (2 * mg[pres][-1], 2 * mh[pres][-1] + 1) if pres.any() else x
                c = [(p, kk) for p, xx, kk in eB if min(ov(x, xx), ov(xe, xx)) <= 16]
                if any(p >= .35 for p, _ in c): continue
                jump = max(ov(x, (2 * a, 2 * b + 1)) for a, b in zip(mg[pres], mh[pres])) if pres.any() else 0.; rows = int((lo >= 0).sum()); rec = [wid, int(A["ya"]), int(k), side, float(A["prob"][k]), int(pres.sum()), far, jump, max([p for p, _ in c], default=0.), rows, nw, (x[0] + x[1]) / 2, yo]
                if KIND == "val":
                    if G is None: zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], yo); zc[:, 3] = np.minimum(zc[:, 3], yo + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = G_all.window(zc) if len(zc) else []
                    yb = yo if side else yo + 1600; xc = (x[0] + x[1]) / 2; inz = any(a[0] <= xc <= a[2] and a[1] < yb + 30 and a[3] > yb - 30 for a in zone); g_ = [g for g in G if (np.abs(g.pts[:, 1] - yb) < 14).any() and np.abs(g.pts[np.abs(g.pts[:, 1] - yb) < 14, 0] - xc).min() < 40]; rec += [inz and len(G) > 0, len(g_) > 0, max([len(g.pts) for g in g_], default=0)]
                out.append(rec)
    return out
if __name__ == "__main__":
    with get_context("fork").Pool(9) as pool: r = [x for a in pool.map(one, sorted(V.KM), chunksize=2) for x in a]
    c = ["id", "ya", "k", "side", "p", "marg", "far", "jump", "p_other", "rows", "nw", "x", "yo"] + (["zone", "ann", "alen"] if KIND == "val" else []); d = pd.DataFrame(r, columns=c); d.to_parquet(f"/workspace/scratch/fx/brk/ext_{KIND}.parquet"); print(KIND, len(d), "borders where a kept curve stops")
    if KIND == "val":
        z = d[d.zone]; print("inside the zone", len(z), "annotated next door", round(z.ann.mean(), 3)); z = z.assign(F=pd.cut(z.far, [-1, 0, 3, 5, 6]), P=pd.cut(z.p, [.34, .7, .95, 1.01]), O=pd.cut(z.p_other, [-1, .05, .15, .35])); print(z.groupby(["F", "P"], observed=True).agg(n=("ann", "size"), ann=("ann", "mean"), alen=("alen", "median")).round(2).unstack().to_string()); print(z[z.far >= 5].groupby(["O", "P"], observed=True).agg(n=("ann", "size"), ann=("ann", "mean")).round(2).unstack().to_string()); q = z[(z.far >= 5) & z.ann]; print("length of the annotated curve next door (far margin present):", q.alen.quantile([.1, .25, .5, .75]).tolist())
