"""value of ADDING each left-out candidate of a window (official matching on the candidate's own path), with the free space around it.   lone.py <out>"""
import sys, json, math; OUT = sys.argv[1]; sys.path.insert(0, "/workspace/scratch/fx"); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment as lsa
import fastscore as FS
V, M = FS.V, FS.M; TAU = .35
def poly(lo, hi, ya):
    r = np.flatnonzero(lo >= 0)
    if len(r) < 4: return None
    x = lo[r].astype(float) + hi[r] + .5; y = ya + 2. * r + .5; c = np.flatnonzero(np.diff(r) > 8) + 1; return [np.stack([a, b], 1) for a, b in zip(np.split(x, c), np.split(y, c)) if len(a) >= 2]
def S_of(F, nG):
    if F.shape[0] == 0: return 0.
    r, q = lsa(-F); ok = F[r, q] >= .5; n = int(ok.sum()); d = n + .5 * (nG - n) + .5 * (F.shape[0] - n); return float(F[r, q][ok].sum() / d) if d else 0.
def one(wid):
    c, z = FS.SOL[wid]; G_all = M._Parts(M._parse_curves(c, ValueError, "gt")); zone = np.asarray(M._parse_zone(z), float); W = V.L.windows_of(wid, V.KM[wid]); o = []; nw = 0; span = []
    for w in W:
        for k in np.flatnonzero(w["prob"] >= TAU):
            r = w["lo"][k] >= 0
            if r.sum() >= 4: x = w["lo"][k][r].astype(float) + w["hi"][k][r] + .5; span.append((int(w["ya"]), *np.quantile(x, [.05, .95])))
    sp = np.array(span) if span else np.zeros((0, 3)); wins = {int(w["ya"]): w for w in W}
    for ya in np.arange(math.floor(zone[:, 1].min() / 1600) * 1600, zone[:, 3].max(), 1600):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0: continue
        G = G_all.window(zc)
        if not G: continue
        nw += 1; w = wins.get(int(ya))
        if w is None: continue
        f = w["prob"]; P = {}
        for k in np.flatnonzero(f >= .03):
            p = poly(w["lo"][k], w["hi"][k], ya); p = M._prepare_sampled([M._Sampled(*M._sample_curve(p))], zc) if p else None
            if p is not None: P[k] = p
        kept = [k for k in P if f[k] >= TAU]; FK = np.array([[M._pair_f(P[k], g) for g in G] for k in kept]).reshape(len(kept), len(G)); S0 = S_of(FK, len(G)); here = sp[sp[:, 0] == ya] if len(sp) else sp; nk = int((f >= TAU).sum())
        for k in P:
            if f[k] >= TAU: continue
            r = w["lo"][k] >= 0; x = w["lo"][k][r].astype(float) + w["hi"][k][r] + .5; a, b = np.quantile(x, [.05, .95]); gap = lambda s: float(np.min(np.maximum(0, np.maximum(a - s[:, 2], s[:, 1] - b)))) if len(s) else 9999.; FB = np.array([[M._pair_f(P[k], g) for g in G]]); S1 = S_of(np.concatenate([FK, FB]), len(G))
            o.append((wid, int(ya), int(k), float(f[k]), S0, S1 - S0, float(FB.max()), gap(here), gap(sp), len(kept), nk, len(G), float(b - a), int(r.sum())))
    return [x + (nw,) for x in o]
if __name__ == "__main__":
    FS.prep(); V.SPEC = {}
    with get_context("fork").Pool(9) as pool: r = pool.map(one, [w for w in FS.order(list(V.KM)) if w in FS.SOL], chunksize=2)
    d = pd.DataFrame([x for q in r for x in q], columns=["id", "ya", "k", "f", "S0", "dS", "Fb", "gap", "gapw", "nkz", "nk", "ng", "wd", "rows", "nw"]); d.to_parquet(OUT); N = d.id.nunique(); d["v"] = 100 * d.dS / d.nw / N; print(len(d), "left-out candidates inside the zone,", N, "wells")
    for nm, s in (("no kept curve within 24 px (window)", d.gap > 24), ("no kept curve within 24 px (whole well)", d.gapw > 24), ("overlapping / near a kept curve", d.gap <= 24)):
        q = d[s]; print(nm); print(q.groupby(pd.cut(q.f, [.03, .05, .1, .15, .2, .25, .3, .35])).agg(n=("v", "size"), hit=("Fb", lambda x: float((x >= .5).mean())), mean_dS=("dS", "mean"), total_pt=("v", "sum"), zone_empty=("nkz", lambda x: float((x == 0).mean()))).round(4).to_string())
