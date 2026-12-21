"""held-out wells of the 1,700 px layout: annotated and kept curves per window in every zone column, with candidate scores and the matched state"""
import sys, os, math; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment as lsa
import rowdiag as D
V, L, M = D.V, D.L, D.M; DEC = dict(D.DEC); DEC["tau"] = 0.005
G_ = pd.read_parquet("/workspace/scratch/fx/dupl/wells.parquet"); WANT = set(G_[(G_.W == 1700) & (G_.part == "b12")].index)


def one(wid):
    ws = L.windows_of(wid, V.KM[wid]); per = [L.wc_ident(w, **DEC) for w in ws]; curves, where = L.pack_ident(per); pred = M._parse_curves(L.mt.curves_to_json(curves, ndigits=1), ValueError, "pred") if curves else []
    G_all, P_all = M._Parts(D.GT[wid]), M._Parts(pred); zone = D.ZONE[wid]; by = {int(w["ya"]): i for i, w in enumerate(ws)}; cols = sorted({(round(a[0]), round(a[2])) for a in zone}); out = []
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; wi = by.get(int(ya))
        if len(zc) == 0 or wi is None: continue
        G = G_all.window(zc)
        if not G: continue
        P, pj = [], []
        for i in np.flatnonzero((P_all.ymax >= zc[:, 1].min()) & (P_all.ymin <= zc[:, 3].max())) if len(pred) else []:
            c = M._prepare_sampled([P_all.curves[i]], zc)
            if c is not None: P.append(c); pj.append(int(i))
        inv = {j: i for i, j in where[wi].items()}; f = np.array([per[wi][inv[j]]["s"] if j in inv else 0.0 for j in pj]); F = D.fmat(P, G)[0] if P else np.zeros((0, len(G))); kept = np.flatnonzero(f >= .35)
        Fk = np.where(F[kept] >= .5, F[kept], 0); r, q = lsa(-Fk) if len(kept) else (np.zeros(0, int), np.zeros(0, int)); ok = Fk[r, q] >= .5 if len(kept) else np.zeros(0, bool); pp = set(kept[r[ok]].tolist()) if len(kept) else set(); pg = set(q[ok].tolist()) if len(kept) else set()
        gx = np.array([np.median(g.pts[:, 0]) for g in G]); px = np.array([np.median(p.pts[:, 0]) for p in P]) if P else np.zeros(0)
        PP = D.fmat(P, P)[0] if P else np.zeros((0, 0))
        for c0, c1 in cols:
            gi = np.flatnonzero((gx >= c0) & (gx <= c1)); pi = np.flatnonzero((px >= c0) & (px <= c1)); ki = [i for i in pi if f[i] >= .35]
            out.append((wid, int(ya), c0, c1, len(gi), len(ki), sum(1 for j in gi if j not in pg), sum(1 for i in ki if i not in pp), np.sort(f[pi])[::-1][:14].round(4).tolist()))
    return out


if __name__ == "__main__":
    sol = L.sol_b12()
    for w, cv, z in zip(sol.id, sol.curves, sol.zone): D.GT[w] = M._parse_curves(cv, ValueError, "gt"); D.ZONE[w] = np.asarray(M._parse_zone(z), float)
    J = sorted((w for w in V.KM if w in D.GT and w in WANT), key=lambda w: -os.path.getsize(f"{L.PRED_OF.get(w, L.PRED)}/{w}.npz"))
    with get_context("fork").Pool(9) as pool: r = pool.map(one, J, chunksize=1)
    pd.DataFrame([x for a in r for x in a], columns=["id", "ya", "x0", "x1", "kg", "kp", "miss", "spur", "f"]).to_parquet("/workspace/scratch/fx/dupl/cnt.parquet"); print(len(J), "wells")
