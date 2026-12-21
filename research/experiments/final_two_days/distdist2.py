"""Distance distribution of the misses inside pairs (stroke-free j256 frame, b12): predicted points -> paired annotation (precision side)
and annotation points -> paired prediction (recall side), in px bands beyond the 4 px tolerance; weighted as the metric weighs them."""
import sys, os, math, time
sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
import variants_g1 as V
L = V.L; M = L.official(); TAU = M.TAU
GT, ZONE = {}, {}
DEC = dict(L.DEC); DEC.update({"max_jump": 256.0, "max_gap": 8})
EDGES = np.array([4.0, 6.0, 8.0, 12.0, 24.0, 48.0, 1e9])


def one(wid):
    _, js, nv = V.build(wid)
    pred = M._parse_curves(js, ValueError, "pred")
    gt = GT[wid]; zone = ZONE[wid]
    G_all, P_all = M._Parts(gt), M._Parts(pred)
    out = []
    ch = M.WINDOW
    for ya in np.arange(math.floor(zone[:, 1].min() / ch) * ch, zone[:, 3].max(), ch):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + ch)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        G = G_all.window(zc)
        if not G or not len(pred):
            continue
        P = [c for c in (M._prepare_sampled([P_all.curves[i]], zc) for i in np.flatnonzero((P_all.ymax >= zc[:, 1].min()) & (P_all.ymin <= zc[:, 3].max()))) if c is not None]
        if not P:
            continue
        n_p, n_g = len(P), len(G)
        F = np.zeros((n_p, n_g))
        for i in range(n_p):
            for j in range(n_g):
                f = M._pair_f(P[i], G[j]); F[i, j] = f
        r, c = linear_sum_assignment(-F); ok = F[r, c] >= 0.5
        den = (n_g + n_p) / 2.0
        for i, j in zip(r[ok], c[ok]):
            dp, _ = G[j].tree.query(P[i].pts, distance_upper_bound=64.0)
            dg, _ = P[i].tree.query(G[j].pts, distance_upper_bound=64.0)
            hp = np.histogram(dp[dp > TAU + 1e-9], bins=EDGES)[0] / len(dp)        # shares of the predicted points per band
            hg = np.histogram(dg[dg > TAU + 1e-9], bins=EDGES)[0] / len(dg)
            pr = float((dp <= TAU + 1e-9).mean()); rc = float((dg <= TAU + 1e-9).mean())
            out.append((wid, int(ya), den, pr, rc) + tuple(hp) + tuple(hg))
    return out


if __name__ == "__main__":
    import json
    V.SPEC = json.loads(sys.argv[1]); TAG = V.SPEC.get("tag", "x")
    sol = L.sol_b12()
    for wid, cv, z in zip(sol.id, sol.curves, sol.zone):
        GT[wid] = M._parse_curves(cv, ValueError, "gt"); ZONE[wid] = np.asarray(M._parse_zone(z), float)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, sorted(w for w in V.KM if w in GT), chunksize=1)
    names = ["4-6", "6-8", "8-12", "12-24", "24-48", ">48"]
    T = pd.DataFrame([r for rr in res for r in rr], columns=["id", "ya", "den", "P", "R"] + ["p_" + n for n in names] + ["g_" + n for n in names])
    T.to_parquet(f"/workspace/scratch/fx/distdist_{TAG}.parquet")
    nwin = T.groupby("id").ya.nunique(); nw = T.id.map(nwin); n_wells = 415
    T["F"] = 2 * T.P * T.R / (T.P + T.R)
    # first-order loss attribution: dF/dP * (share of points in band) etc., weighted per window / well
    dFdP = 2 * T.R ** 2 / (T.P + T.R) ** 2; dFdR = 2 * T.P ** 2 / (T.P + T.R) ** 2
    wt = 1.0 / T.den / nw / n_wells * 100
    print(f"[{TAG}] pairs", len(T), "| S-relevant: mean P %.4f R %.4f" % (T.P.mean(), T.R.mean()), "| precision-side loss by distance band (pt plain, first order):")
    print("  " + " | ".join(f"{n} px: {(wt * dFdP * T['p_' + n]).sum():.3f}" for n in names), "| total %.3f" % sum((wt * dFdP * T['p_' + n]).sum() for n in names))
    print("recall-side loss by distance band (pt plain, first order):")
    print("  " + " | ".join(f"{n} px: {(wt * dFdR * T['g_' + n]).sum():.3f}" for n in names), "| total %.3f" % sum((wt * dFdR * T['g_' + n]).sum() for n in names))
