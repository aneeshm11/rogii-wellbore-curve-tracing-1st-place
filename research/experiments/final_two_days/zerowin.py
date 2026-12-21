"""12-19: the windows that score < 0.5 (b12, per-mode K3.5 frame). For each such window: would a vertical displacement of the
annotation against our kept curves repair it? Search dy in [-400, 400] (step 2) and dx in [-12, 12] for the shift that
maximises the window score of the stroke-free frame; report per well the windows, the best shifts and the repaired score."""
import sys, os, math, time
sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
import variants_g1 as V
L = V.L; M = L.official(); TAU = M.TAU
GT, ZONE = {}, {}
DEC = dict(L.DEC); DEC.update({"max_jump": 256.0, "max_gap": 8})
X = "/workspace/scratch/fx"
LOW = pd.read_parquet(f"{X}/dc_k35_win.parquet"); LOW = LOW[LOW.S < 0.5]
LW = {wid: set(g.ya.tolist()) for wid, g in LOW.groupby("id")}


def score(Gp, Pp):
    """window score from lists of point arrays (annotated, predicted) with the metric's rules (no 50-px re-clipping)"""
    n_g, n_p = len(Gp), len(Pp)
    if n_p == 0:
        return 0.0
    tg = [cKDTree(g) for g in Gp]; tp = [cKDTree(p) for p in Pp]
    F = np.zeros((n_p, n_g))
    for i in range(n_p):
        for j in range(n_g):
            dp, _ = tg[j].query(Pp[i], distance_upper_bound=TAU + 1e-9); pr = np.isfinite(dp).mean()
            if pr == 0:
                continue
            dg, _ = tp[i].query(Gp[j], distance_upper_bound=TAU + 1e-9); rc = np.isfinite(dg).mean()
            F[i, j] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    Fm = np.where(F >= 0.5, F, 0.0)
    r, c = linear_sum_assignment(-Fm); ok = Fm[r, c] >= 0.5; k = int(ok.sum())
    return float(Fm[r, c][ok].sum() / (k + 0.5 * (n_g - k) + 0.5 * (n_p - k)))


def one(wid):
    ws = L.windows_of(wid, V.KM[wid])
    per = [L.wc_ident(w, **DEC) for w in ws]
    curves, where = L.pack_ident(per)
    pred = M._parse_curves(L.mt.curves_to_json(curves, ndigits=1), ValueError, "pred") if curves else []
    gt = GT[wid]; zone = ZONE[wid]
    G_all, P_all = M._Parts(gt), M._Parts(pred)
    # all predicted points of the well (for shifted lookups the window of predictions must be wider than the annotation's)
    out = []
    ch = M.WINDOW
    for ya in sorted(LW[wid]):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + ch)
        zc = zc[zc[:, 3] > zc[:, 1]]
        G = G_all.window(zc)
        if not G:
            continue
        zw = zone.copy(); zw[:, 1] = np.maximum(zw[:, 1], ya - 500); zw[:, 3] = np.minimum(zw[:, 3], ya + ch + 500)   # predictions: +-500 rows, x-range of the zone
        zw = zw[zw[:, 3] > zw[:, 1]]
        P = [c for c in (M._prepare_sampled([P_all.curves[i]], zw) for i in range(len(P_all.curves))) if c is not None]
        Gp = [g.pts for g in G]
        base = score(Gp, [p.pts[(p.pts[:, 1] >= zc[:, 1].min()) & (p.pts[:, 1] <= zc[:, 3].max())] for p in P if ((p.pts[:, 1] >= zc[:, 1].min()) & (p.pts[:, 1] <= zc[:, 3].max())).sum() >= 50]) if P else 0.0
        best = (base, 0, 0)
        if P:
            # coarse search on a subsample of the annotation points: share of annotation points within TAU of ANY predicted point
            allp = cKDTree(np.concatenate([p.pts for p in P])[::2])
            gall = np.concatenate(Gp)[::3]
            cand = []
            for dy in range(-400, 401, 4):
                for dx in (-8, -4, 0, 4, 8):
                    d, _ = allp.query(gall + np.array([dx, dy], float), distance_upper_bound=TAU + 1e-9)
                    cand.append((float(np.isfinite(d).mean()), dy, dx))
            cand.sort(reverse=True)
            for cov, dy, dx in cand[:3]:
                y0, y1 = zc[:, 1].min() + dy, zc[:, 3].max() + dy
                Pw = [p.pts[(p.pts[:, 1] >= y0) & (p.pts[:, 1] <= y1)] for p in P]
                Pw = [p for p in Pw if len(p) >= 50]
                s = score([g + np.array([dx, dy], float) for g in Gp], Pw)
                if s > best[0]:
                    best = (s, dy, dx)
        out.append(dict(id=wid, ya=int(ya), n_g=len(G), n_p_win=len(P), S_base=base, S_best=best[0], dy=best[1], dx=best[2]))
    return out


if __name__ == "__main__":
    sol = L.sol_b12()
    for wid, cv, z in zip(sol.id, sol.curves, sol.zone):
        GT[wid] = M._parse_curves(cv, ValueError, "gt"); ZONE[wid] = np.asarray(M._parse_zone(z), float)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, sorted(LW), chunksize=1)
    T = pd.DataFrame([r for rr in res for r in rr]); T.to_parquet(f"{X}/zerowin.parquet")
    nwin = pd.read_parquet(f"{X}/dc_k35_win.parquet").groupby("id").size()
    T["wt"] = 1.0 / T.id.map(nwin) / 415 * 100
    print("low windows", len(T), "wells", T.id.nunique(), "| loss now %.3f pt | repaired by a per-window shift: %.3f pt recovered" % (((1 - T.S_base) * T.wt).sum(), ((T.S_best - T.S_base) * T.wt).sum()))
    g = T.groupby("id").agg(n=("ya", "size"), S_base=("S_base", "mean"), S_best=("S_best", "mean"), dy_med=("dy", "median"), dy_min=("dy", "min"), dy_max=("dy", "max"), n_g=("n_g", "mean"), n_p=("n_p_win", "mean"), rec=("wt", lambda s: 0.0))
    g["rec_pt"] = ((T.S_best - T.S_base) * T.wt).groupby(T.id).sum(); g["loss_pt"] = ((1 - T.S_base) * T.wt).groupby(T.id).sum()
    print(g.drop(columns=["rec"]).sort_values("loss_pt", ascending=False).round(3).head(45).to_string())
