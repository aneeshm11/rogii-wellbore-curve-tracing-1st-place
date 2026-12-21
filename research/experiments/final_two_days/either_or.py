"""12-19: pairs of doubtful candidates and the annotator's joint choice (labels: the metric's own matching when every candidate with f >= 0.15 is offered).
  either_or.py <i/n>   -> fx/eo_<i>.parquet"""
import sys, os, math, time
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); SH = sys.argv[1]; sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment as lsa
import rowdiag as D
V, L, M = D.V, D.L, D.M; DEC = dict(D.DEC); DEC["tau"] = 0.15


def one(wid):
    ws = L.windows_of(wid, V.KM[wid]); per = [L.wc_ident(w, **DEC) for w in ws]; curves, where = L.pack_ident(per); pred = M._parse_curves(L.mt.curves_to_json(curves, ndigits=1), ValueError, "pred") if curves else []; G_all, P_all = M._Parts(D.GT[wid]), M._Parts(pred); zone = D.ZONE[wid]; by = {int(w["ya"]): i for i, w in enumerate(ws)}; out = []; nw = 0
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; wi = by.get(int(ya))
        if len(zc) == 0 or wi is None or not len(pred): continue
        G = G_all.window(zc); P, pj = [], []
        if not G: continue
        nw += 1
        for i in np.flatnonzero((P_all.ymax >= zc[:, 1].min()) & (P_all.ymin <= zc[:, 3].max())):
            c = M._prepare_sampled([P_all.curves[i]], zc)
            if c is not None: P.append(c); pj.append(int(i))
        inv = {j: i for i, j in where[wi].items()}; idx = [inv.get(j) for j in pj]; f = np.array([per[wi][i]["s"] if i is not None else 0 for i in idx]); mid = np.flatnonzero((f >= 0.15) & (f <= 0.85))
        if len(mid) < 2: continue
        F = D.fmat(P, G)[0]; r, c = lsa(-np.where(F >= 0.5, F + 1e-3 * f[:, None], 0.0)); ok = {int(a) for a, b in zip(r, c) if F[a, b] >= 0.5}; w = ws[wi]
        for x in range(len(mid)):
            for y in range(x + 1, len(mid)):
                i, j = mid[x], mid[y]; ki, kj = per[wi][idx[i]]["k"], per[wi][idx[j]]["k"]; la, ha, lb, hb = (w[q][t].astype(np.int32) for q, t in (("lo", ki), ("hi", ki), ("lo", kj), ("hi", kj))); pa, pb = la >= 0, lb >= 0; both = pa & pb; m = min(pa.sum(), pb.sum())
                if m < 50 or both.sum() < 0.5 * m: continue
                d = 2 * np.maximum(0, np.maximum(la - hb, lb - ha))[both]; out.append((wid, int(ya), f[i], f[j], float(np.median(d)), float((d > 4).mean()), int(i in ok), int(j in ok), len(G), int((f >= 0.35).sum())))
    return [o + (nw,) for o in out]


if __name__ == "__main__":
    t0 = time.time(); sol = L.sol_b12(); i, n = map(int, SH.split("/"))
    for w, cv, z in zip(sol.id, sol.curves, sol.zone): D.GT[w] = M._parse_curves(cv, ValueError, "gt"); D.ZONE[w] = np.asarray(M._parse_zone(z), float)
    with get_context("fork").Pool(9) as pool: r = pool.map(one, sorted((w for w in V.KM if w in D.GT), key=lambda w: -os.path.getsize(f"{L.PRED_OF.get(w, L.PRED)}/{w}.npz"))[i::n], chunksize=1)
    pd.DataFrame([x for a in r for x in a], columns=["id", "ya", "f1", "f2", "dist", "far", "y1", "y2", "n_g", "n_kept", "nw"]).to_parquet(f"/workspace/scratch/fx/eo_{i}.parquet"); print(f"{time.time() - t0:.0f}s")
