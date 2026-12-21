"""failure census of a labelled frame (env SOL_PATH, G1_PRED, G1_TABLE, G1_COL as in frame_strips.sh):  census.py <out parquet> [i/n]
per well: official score of the plain decode, loss by type, best constant shift of the annotation (label defect), share of the annotation and of our curves that lies on ink,
recall of the annotation by ALL candidates (score >= .02), number of kept curves, annotated curves, share of kept path inside the zone"""
import sys, os, math; OUT = sys.argv[1]; SH = sys.argv[2] if len(sys.argv) > 2 else "0/1"; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment as lsa
from scipy.spatial import cKDTree
import rowdiag as D
from lib import store
V, L, M = D.V, D.L, D.M; DEC = dict(D.DEC); DEC.update(max_jump=256.0, max_gap=8, tau=0.02)
def ink_share(st, pts, H, W):
    if len(pts) == 0: return np.nan
    p = pts[np.linspace(0, len(pts) - 1, min(len(pts), 3000)).astype(int)]; y = np.clip(np.rint(p[:, 1]).astype(int), 0, H - 1); x = np.clip(np.rint(p[:, 0]).astype(int), 0, W - 1); o = np.argsort(y); y, x = y[o], x[o]; hit = n = 0
    for y0 in np.unique(y // 2000) * 2000:
        m = (y >= y0) & (y < y0 + 2000)
        if not m.any(): continue
        im = st.rows(int(y0), int(min(H, y0 + 2000))); g = im.min(2) if im.ndim == 3 else im; k = g < 190
        for d in (-2, -1, 0, 1, 2): pass
        yy = y[m] - y0; q = np.zeros(m.sum(), bool)
        for d in range(-2, 3): q |= k[np.minimum(yy, k.shape[0] - 1), np.clip(x[m] + d, 0, W - 1)]
        hit += q.sum(); n += len(q)
    return hit / max(1, n)
def one(wid):
    try:
        ws = L.windows_of(wid, V.KM[wid]); per = [L.wc_ident(w, **DEC) for w in ws]; curves, where = L.pack_ident(per); pred = M._parse_curves(L.mt.curves_to_json(curves, ndigits=1), ValueError, "pred") if curves else []; G_all, P_all = M._Parts(D.GT[wid]), M._Parts(pred); zone = D.ZONE[wid]; by = {int(w["ya"]): i for i, w in enumerate(ws)}; st = store.open_store(wid); H, W = st.shape[:2]
        acc = np.zeros(9); nw = 0; Gp, Kp, SS = [], [], []; insz = []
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
            Fk = F[kept] if len(kept) else np.zeros((0, len(G))); r, q = lsa(-Fk) if len(kept) else (np.zeros(0, int), np.zeros(0, int)); ok = Fk[r, q] >= .5 if len(kept) else np.zeros(0, bool); n = int(ok.sum()); D_ = n + .5 * (len(G) - n) + .5 * (len(kept) - n); S = Fk[r, q][ok].sum() / D_ if D_ else 0.0; SS.append(S); pg = set(q[ok].tolist()) if len(kept) else set()
            any_ = np.zeros(len(G), bool)
            for j, g in enumerate(G):
                if j in pg: continue
                a = F[:, j].max() if len(P) else 0.0; acc[1 if (len(kept) and Fk[:, j].max() >= .5) else (2 if a >= .5 else 3)] += .5 / max(.5, D_)
            acc[4] += .5 * (len(kept) - n) / max(.5, D_); acc[5] += len(kept); acc[6] += len(G)
            Gp += [g.pts for g in G]; Kp += [P[i].pts for i in kept]
        if nw == 0: return None
        gp = np.concatenate(Gp) if Gp else np.zeros((0, 2)); kp = np.concatenate(Kp) if Kp else np.zeros((0, 2)); allp = np.concatenate([c.pts for c in P_all.curves]) if len(pred) else np.zeros((0, 2)); sub = gp[np.linspace(0, len(gp) - 1, min(len(gp), 6000)).astype(int)] if len(gp) else gp; rc = rs = 0.0; best = (0, 0)
        if len(sub) and len(allp):
            T = cKDTree(allp[:: max(1, len(allp) // 400000)]); h = lambda dx, dy: float(np.isfinite(T.query(sub + [dx, dy], distance_upper_bound=4.5)[0]).mean()); rc = h(0, 0); rs = rc
            if rc < .7:
                for dy in range(-80, 81, 8):
                    for dx in range(-32, 33, 8):
                        v = h(dx, dy)
                        if v > rs: rs, best = v, (dx, dy)
        a, b = ink_share(st, gp, H, W), ink_share(st, kp, H, W); st.close()
        return (wid, W, H, nw, float(np.mean(SS)), acc[1] / nw, acc[2] / nw, acc[3] / nw, acc[4] / nw, acc[5] / nw, acc[6] / nw, rc, rs, best[0], best[1], a, b, max((w["prob"].max() if len(w["prob"]) else 0) for w in ws))
    except Exception:
        import traceback; print(wid, traceback.format_exc()[-300:], flush=True); return None
if __name__ == "__main__":
    sol = L.sol_b12(); i, n = map(int, SH.split("/"))
    for w, cv, z in zip(sol.id, sol.curves, sol.zone): D.GT[w] = M._parse_curves(cv, ValueError, "gt"); D.ZONE[w] = np.asarray(M._parse_zone(z), float)
    ids = sorted((w for w in V.KM if w in D.GT), key=lambda w: -os.path.getsize(f"{L.PRED_OF.get(w, L.PRED)}/{w}.npz"))[i::n]
    with get_context("fork").Pool(9) as pool: r = [x for x in pool.imap_unordered(one, ids, chunksize=1) if x]
    d = pd.DataFrame(r, columns=["id", "W", "H", "nw", "S", "m_dup", "m_drop", "m_none", "spur", "kept", "ng", "rec_all", "rec_shift", "dx", "dy", "ink_gt", "ink_kept", "pmax"]); d.to_parquet(OUT.replace(".parquet", f"_{i}.parquet")); print(len(d), "wells | mean S", round(d.S.mean(), 4), "| below .6:", int((d.S < .6).sum()), "| share of all loss in them", round(float((1 - d.S)[d.S < .6].sum() / (1 - d.S).sum()), 3))
