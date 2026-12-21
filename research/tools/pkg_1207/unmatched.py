"""Classify every unmatched annotated curve and every unmatched kept prediction on b12 (production pipeline) by its
relation to the other side: lies on a curve that is matched elsewhere (split / merge / duplicate), partial, or clean."""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data, mt, imio
import stage2
PRED = sys.argv[1] if len(sys.argv) > 1 else "/workspace/rogii/work/runs/merged/s06m2_c03_c04/val"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/workspace/scratch/geo/unmatched.parquet"
COL = "s2"; TAU = 0.35
T = pd.read_parquet(f"{PRED}/cands_s2.parquet", columns=["id", "ya", "k", COL])
GS = {i: g for i, g in T.groupby("id")}

def _split(c):
    parts, cur = [], []
    for p in c:
        if p is None:
            if len(cur) >= 2: parts.append(cur)
            cur = []
        else: cur.append(p)
    if len(cur) >= 2: parts.append(cur)
    return parts

def yov(a, b):  # share of a's depth span that lies inside b's depth span
    a0, a1 = a[:, 1].min(), a[:, 1].max(); b0, b1 = b[:, 1].min(), b[:, 1].max()
    return float(max(min(a1, b1) - max(a0, b0), 0) / max(a1 - a0, 1.0))

def one(wid):
    m = mt.M()
    try:
        gt, zone = imio.load_ann(wid)
        pc = stage2.well_curves(PRED, wid, GS[wid], COL, TAU)
        pc = json.loads(mt.curves_to_json(pc)); pc = [[np.asarray(p, float) for p in _split(c)] for c in pc]
        zone = np.asarray(zone, float)
        G_all, P_all = m._Parts(mt.to_arrays(gt)), m._Parts(mt.to_arrays(pc))
    except Exception as e:
        return [dict(id=wid, err=repr(e))]
    rows = []
    from scipy.optimize import linear_sum_assignment
    for ya, zc in mt.windows(zone):
        G = G_all.window(zc)
        if not G: continue
        P = P_all.window(zc)
        nG = len(G)
        if not P:
            for j in range(nG): rows.append(dict(id=wid, ya=ya, side="g", cls="no_pred_in_window", n=len(G[j].pts), n_g=nG, n_p=0, den=0.5 * nG))
            continue
        F, prec, rec = mt.f_matrix(G, P)
        Ft = F.copy(); Ft[Ft < m.PAIR_F_MIN] = 0.0
        r, c = linear_sum_assignment(-Ft); ok = Ft[r, c] >= m.PAIR_F_MIN
        g2p = {int(j): int(i) for i, j in zip(r[ok], c[ok])}; p2g = {int(i): int(j) for i, j in zip(r[ok], c[ok])}
        pairs = len(g2p); den = pairs + 0.5 * (nG - pairs) + 0.5 * (len(P) - pairs)
        for i in range(len(P)):
            if i in p2g: continue
            j = int(np.argmax(prec[i])); ps = float(prec[i, j]); rs = float(rec[i, j])
            d = dict(id=wid, ya=ya, side="p", n=len(P[i].pts), bp=ps, br=rs, bF=float(F[i].max()), n_g=nG, n_p=len(P), den=den, span=float(np.ptp(P[i].pts[:, 1])))
            if ps < 0.1: d["cls"] = "clean_spurious"
            elif ps < 0.5: d["cls"] = "partly_on_annotation"
            elif j in g2p:
                o = P[g2p[j]].pts; d["cls"] = "on_matched_gt"; d["yov"] = yov(P[i].pts, o); d["Fpair"] = float(F[g2p[j], j]); d["rec_pair"] = float(rec[g2p[j], j])
                # would the union of the two predictions score better on that annotated curve?
                from scipy.spatial import cKDTree
                u = np.concatenate([P[i].pts, o]); g = G[j].pts
                pu = float((cKDTree(g).query(u)[0] <= 4.0 + 1e-9).mean()); ru = float((cKDTree(u).query(g)[0] <= 4.0 + 1e-9).mean())
                d["Funion"] = 0.0 if pu + ru == 0 else 2 * pu * ru / (pu + ru)
            else: d["cls"] = "on_unmatched_gt"
            rows.append(d)
        for j in range(nG):
            if j in g2p: continue
            i = int(np.argmax(rec[:, j])); rs = float(rec[i, j]); ps = float(prec[i, j])
            d = dict(id=wid, ya=ya, side="g", n=len(G[j].pts), bp=ps, br=rs, bF=float(F[:, j].max()), n_g=nG, n_p=len(P), den=den, span=float(np.ptp(G[j].pts[:, 1])))
            if rs < 0.1: d["cls"] = "not_covered"
            elif rs < 0.5: d["cls"] = "partly_covered"
            elif i in p2g:
                o = G[p2g[i]].pts; d["cls"] = "covered_by_matched_pred"; d["yov"] = yov(G[j].pts, o); d["Fpair"] = float(F[i, p2g[i]]); d["prec_pair"] = float(prec[i, p2g[i]])
                # is the other annotated curve a near copy of this one (annotation doubles) ?
                from scipy.spatial import cKDTree
                d["gg"] = float((cKDTree(o).query(G[j].pts)[0] <= 4.0 + 1e-9).mean())
            else: d["cls"] = "covered_by_unmatched_pred"
            rows.append(d)
    return rows

if __name__ == "__main__":
    t0 = time.time(); ids = sorted(GS)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr])
    if "err" in d.columns and d.err.notna().any(): print("errors:", d[d.err.notna()].err.head(5).tolist()); d = d[d.err.isna()]
    d.to_parquet(OUT)
    print(f"{d.id.nunique()} wells, unmatched annotated {int((d.side == 'g').sum())}, unmatched predictions {int((d.side == 'p').sum())} | {time.time() - t0:.0f}s")
