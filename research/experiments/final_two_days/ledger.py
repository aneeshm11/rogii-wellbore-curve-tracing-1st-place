"""per-window fate of every curve in the current frame (stroke-free geometry with joins + fill + strips is enough for matching): spurious and missed curves by type.  ledger.py <i/n>"""
import sys, os, math, time
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); SH = sys.argv[1]; sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment as lsa
import rowdiag as D
V, L, M = D.V, D.L, D.M; DEC = dict(D.DEC); DEC["tau"] = 0.02


def one(wid):
    ws = L.windows_of(wid, V.KM[wid]); per = [L.wc_ident(w, **DEC) for w in ws]; curves, where = L.pack_ident(per); pred = M._parse_curves(L.mt.curves_to_json(curves, ndigits=1), ValueError, "pred") if curves else []; G_all, P_all = M._Parts(D.GT[wid]), M._Parts(pred); zone = D.ZONE[wid]; by = {int(w["ya"]): i for i, w in enumerate(ws)}; S, K = [], []; nw = 0
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; wi = by.get(int(ya))
        if len(zc) == 0: continue
        G = G_all.window(zc); P, pj = [], []
        if not G: continue
        nw += 1
        if len(pred):
            for i in np.flatnonzero((P_all.ymax >= zc[:, 1].min()) & (P_all.ymin <= zc[:, 3].max())):
                c = M._prepare_sampled([P_all.curves[i]], zc)
                if c is not None: P.append(c); pj.append(int(i))
        inv = {j: i for i, j in where[wi].items()} if wi is not None else {}; f = np.array([per[wi][inv[j]]["s"] if j in inv else 0.0 for j in pj]); F = D.fmat(P, G)[0] if P else np.zeros((0, len(G))); kept = np.flatnonzero(f >= 0.35); Fk = np.where(F[kept] >= .5, F[kept], 0.0); r, c = lsa(-Fk) if len(kept) else (np.zeros(0, int), np.zeros(0, int)); ok = Fk[r, c] >= .5 if len(kept) else np.zeros(0, bool); pg = {int(b): int(kept[a]) for a, b in zip(r[ok], c[ok])}; pp = set(pg.values()); D_ = len(pg) + .5 * (len(G) - len(pg)) + .5 * (len(kept) - len(pg)); Sw = float(Fk[r, c][ok].sum() / D_) if D_ else 0.0
        for i in kept:
            if int(i) in pp: continue
            b = F[i]; j = int(b.argmax()) if len(G) else -1; t = "duplicate of a traced curve" if b[j] >= .5 else ("near miss" if b[j] >= .1 else "curve nobody traced"); S.append((wid, int(ya), float(f[i]), t, float(b[j]), len(G), len(kept), Sw, D_))
        for j in range(len(G)):
            if j in pg: continue
            a = F[:, j]; kk = [i for i in kept if F[i, j] >= .5]; dd = [i for i in range(len(P)) if f[i] < .35 and F[i, j] >= .5]; t = "coincides with a traced curve" if kk else ("we had it and dropped it" if dd else ("near miss" if len(a) and a.max() >= .1 else "no candidate at all")); K.append((wid, int(ya), max([f[i] for i in dd], default=0.0), t, float(a.max()) if len(a) else 0.0, len(G), len(kept), Sw, D_, len(G[j].pts)))
    return [x + (nw,) for x in S], [x + (nw,) for x in K]


if __name__ == "__main__":
    t0 = time.time(); sol = L.sol_b12(); i, n = map(int, SH.split("/"))
    for w, cv, z in zip(sol.id, sol.curves, sol.zone): D.GT[w] = M._parse_curves(cv, ValueError, "gt"); D.ZONE[w] = np.asarray(M._parse_zone(z), float)
    with get_context("fork").Pool(9) as pool: r = pool.map(one, sorted((w for w in V.KM if w in D.GT), key=lambda w: -os.path.getsize(f"{L.PRED_OF.get(w, L.PRED)}/{w}.npz"))[i::n], chunksize=1)
    pd.DataFrame([x for a, _ in r for x in a], columns=["id", "ya", "f", "type", "F", "ng", "nk", "S", "D", "nw"]).to_parquet(f"/workspace/scratch/fx/led_s{i}.parquet"); pd.DataFrame([x for _, a in r for x in a], columns=["id", "ya", "f", "type", "F", "ng", "nk", "S", "D", "len", "nw"]).to_parquet(f"/workspace/scratch/fx/led_m{i}.parquet"); print(f"{time.time() - t0:.0f}s")
