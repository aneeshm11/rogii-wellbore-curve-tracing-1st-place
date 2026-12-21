"""12-19: near pairs on b12 (stroke-free frame, j256): after the metric's own pairing (F >= 0.5), the unpaired kept curves and missed annotations of a window
are matched again on F >= 0.02 -> fx/near.parquet (id, ya, k, gi, P, R, F, n_g, n_p, nwin)"""
import sys, os, math, time
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1")
OUT = sys.argv[1]; sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment as lsa
import rowdiag as D
V, L, M = D.V, D.L, D.M


def one(wid):
    ws = L.windows_of(wid, V.KM[wid]); per = [L.wc_ident(w, **D.DEC) for w in ws]; curves, where = L.pack_ident(per); pred = M._parse_curves(L.mt.curves_to_json(curves, ndigits=1), ValueError, "pred") if curves else []
    G_all, P_all = M._Parts(D.GT[wid]), M._Parts(pred); zone = D.ZONE[wid]; by = {int(w["ya"]): i for i, w in enumerate(ws)}; out = []
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; wi = by.get(int(ya))
        if len(zc) == 0 or wi is None or not len(pred): continue
        G = G_all.window(zc); P, pj = [], []
        if not G: continue
        for i in np.flatnonzero((P_all.ymax >= zc[:, 1].min()) & (P_all.ymin <= zc[:, 3].max())):
            c = M._prepare_sampled([P_all.curves[i]], zc)
            if c is not None: P.append(c); pj.append(int(i))
        if not P: continue
        F, PR, RC = D.fmat(P, G); Fm = np.where(F >= 0.5, F, 0.0); r, c = lsa(-Fm); ok = Fm[r, c] >= 0.5; fp = np.setdiff1d(np.arange(len(P)), r[ok]); fg = np.setdiff1d(np.arange(len(G)), c[ok]); inv = {j: i for i, j in where[wi].items()}
        if len(fp) == 0 or len(fg) == 0: continue
        S = F[np.ix_(fp, fg)]; r, c = lsa(-S)
        for a, b in zip(r, c):
            ci = inv.get(pj[fp[a]])
            if S[a, b] >= 0.02 and ci is not None: i, j = fp[a], fg[b]; out.append(dict(id=wid, ya=int(ya), k=int(per[wi][ci]["k"]), gi=int(j), P=float(PR[i, j]), R=float(RC[i, j]), F=float(F[i, j]), n_g=len(G), n_p=len(P), nwin=len(ws), s=float(per[wi][ci]["s"])))
    return out


if __name__ == "__main__":
    t0 = time.time(); sol = L.sol_b12()
    for w, cv, z in zip(sol.id, sol.curves, sol.zone): D.GT[w] = M._parse_curves(cv, ValueError, "gt"); D.ZONE[w] = np.asarray(M._parse_zone(z), float)
    with get_context("fork").Pool(9) as pool: r = pool.map(one, sorted((w for w in V.KM if w in D.GT), key=lambda w: -os.path.getsize(f"{L.PRED_OF.get(w, L.PRED)}/{w}.npz")), chunksize=1)
    d = pd.DataFrame([x for a in r for x in a]); d.to_parquet(OUT); wt = 100.0 / (415 * d.nwin * np.maximum(1, np.maximum(d.n_g, d.n_p)))
    print(f"near pairs {len(d)} in {d.id.nunique()} wells | {time.time() - t0:.0f}s")
    for a, b in ((0.02, 0.1), (0.1, 0.2), (0.2, 0.35), (0.35, 0.5)): m = (d.F >= a) & (d.F < b); print(f"  F {a}-{b}: {int(m.sum())} | precision {d.P[m].median():.2f} recall {d.R[m].median():.2f} | recall >= 0.5: {int((m & (d.R >= 0.5)).sum())} | worth (first order, if each became a full pair) {float(wt[m].sum()):.2f} pt, with recall >= 0.5: {float(wt[m & (d.R >= 0.5)].sum()):.2f} pt")
