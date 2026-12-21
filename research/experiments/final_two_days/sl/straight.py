"""annotated curve-windows by straightness: matched, dropped, no candidate (current frame, held-out)"""
import sys, math; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import numpy as np, pandas as pd, os
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment as lsa
import rowdiag as D
V, L, M = D.V, D.L, D.M; DEC = dict(D.DEC); DEC.update(max_jump=256.0, max_gap=8, tau=0.01)
def one(wid):
    ws = L.windows_of(wid, V.KM[wid]); per = [L.wc_ident(w, **DEC) for w in ws]; curves, where = L.pack_ident(per); pred = M._parse_curves(L.mt.curves_to_json(curves, ndigits=1), ValueError, "pred") if curves else []; G_all, P_all = M._Parts(D.GT[wid]), M._Parts(pred); zone = D.ZONE[wid]; by = {int(w["ya"]): i for i, w in enumerate(ws)}; out = []; nw = 0
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; wi = by.get(int(ya))
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        nw += 1; P, pj = [], []
        for i in (np.flatnonzero((P_all.ymax >= zc[:, 1].min()) & (P_all.ymin <= zc[:, 3].max())) if len(pred) else []):
            c = M._prepare_sampled([P_all.curves[i]], zc)
            if c is not None: P.append(c); pj.append(int(i))
        inv = {j: i for i, j in where[wi].items()} if wi is not None else {}; f = np.array([per[wi][inv[j]]["s"] if j in inv else 0.0 for j in pj]); F = np.array([[M._pair_f(p, g) for g in G] for p in P]) if P else np.zeros((0, len(G))); kept = np.flatnonzero(f >= .35) if len(f) else np.zeros(0, int)
        Fk = F[kept] if len(kept) else np.zeros((0, len(G))); r, q = lsa(-Fk) if len(kept) else (np.zeros(0, int), np.zeros(0, int)); ok = Fk[r, q] >= .5 if len(kept) else np.zeros(0, bool); pg = set(q[ok].tolist()); D_ = len(pg) + .5 * (len(G) - len(pg)) + .5 * (len(kept) - len(pg))
        for j, g in enumerate(G):
            x = g.pts[:, 0]; y = g.pts[:, 1]; a, b = np.quantile(x, [.02, .98]); k = np.polyfit(y, x, 1) if np.ptp(y) > 100 else (0, x.mean()); res = x - np.polyval(k, y); ra, rb = np.quantile(res, [.02, .98])
            a_ = F[:, j] if len(P) else np.zeros(0); out.append((wid, int(ya), j, float(b - a), float(rb - ra), float(k[0] * 1000), float(np.median(x)), float(np.ptp(y)), len(x), j in pg, float(a_.max()) if len(a_) else 0.0, float(f[a_ >= .5].max()) if (a_ >= .5).any() else 0.0, D_))
    return [o + (nw,) for o in out]
if __name__ == "__main__":
    sol = L.sol_b12()
    for w, cv, z in zip(sol.id, sol.curves, sol.zone): D.GT[w] = M._parse_curves(cv, ValueError, "gt"); D.ZONE[w] = np.asarray(M._parse_zone(z), float)
    with get_context("fork").Pool(9) as pool: r = [x for a in pool.map(one, sorted(w for w in V.KM if w in D.GT), chunksize=1) for x in a]
    d = pd.DataFrame(r, columns=["id", "ya", "j", "xr", "res", "slope", "x", "yr", "n", "hit", "bestF", "bestf", "dw", "nw"]); d["lo"] = 100 * .5 / d.dw.clip(lower=.5) / d.nw / 415; d.to_parquet("/workspace/scratch/fx/sl/gt_b12.parquet"); b = pd.cut(d.res, [-1, 2, 4, 8, 16, 40, 1e5]); z = d[~d.hit]
    g = d.groupby(b, observed=True).agg(n=("hit", "size"), wells=("id", "nunique"), hit=("hit", "mean")); g["missed_pt"] = z.groupby(pd.cut(z.res, [-1, 2, 4, 8, 16, 40, 1e5]), observed=True).lo.sum(); g["no_cand_pt"] = z[z.bestF < .5].groupby(pd.cut(z[z.bestF < .5].res, [-1, 2, 4, 8, 16, 40, 1e5]), observed=True).lo.sum(); print("annotated curve-windows by residual width around a straight line (px)"); print(g.round(3).to_string())
