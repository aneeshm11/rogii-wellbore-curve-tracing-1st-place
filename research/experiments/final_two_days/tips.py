"""swing tips of matched kept curves: how far does the annotation reach beyond (or stay short of) our tip?   b12, production frame"""
import sys, os; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import variants_g1 as V, alt_var as A
L = V.L; M = L.official(); P_ = pd.read_parquet("/workspace/scratch/fx/rd/pairs.parquet", columns=["id", "ya", "k", "gi", "n_g"]); S = {i: (c, z) for i, c, z in L.sol_b12()[["id", "curves", "zone"]].itertuples(index=False)}
def one(wid):
    g_ = P_[P_.id == wid]
    if len(g_) == 0: return np.zeros((0, 8), np.float32)
    ws = {int(w["ya"]): w for w in L.windows_of(wid, V.KM[wid])}; nw = len(ws); G_all = M._Parts(M._parse_curves(S[wid][0], ValueError, "gt")); zone = np.asarray(M._parse_zone(S[wid][1]), float); o = []; mo = {"bw": 0, "pal": 1, "rgb": 2, "rgba": 3, "gray": 4}.get(V.MODE_OF.get(wid, "rgb"), 2)
    for ya, g in g_.groupby("ya"):
        w = ws[int(ya)]; zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = G_all.window(zc)
        for r_ in g.itertuples():
            k = int(r_.k); p = G[int(r_.gi)].pts; lo = w["lo"][k].astype(float); hi = w["hi"][k].astype(float); ok = lo >= 0; R = len(lo); pl = np.where(ok, 2 * lo + .5, np.nan); ph = np.where(ok, 2 * hi + 1.5, np.nan); wt = 100. / (415 * nw * max(1, r_.n_g)) / max(1, len(p)); yb = (p[:, 1] - ya) / 2; order = np.argsort(yb); yb, px = yb[order], p[order, 0]
            for side, e in ((1, ph), (-1, -pl)):
                pad = np.pad(e, 4, constant_values=np.nan); st = np.stack([pad[4 + d: 4 + d + R] for d in range(-4, 5)])
                with np.errstate(all="ignore"): mx = np.nanmax(np.delete(st, 4, 0), 0); mn = np.nanmin(st, 0)
                t = np.flatnonzero(ok & (e >= mx) & (e - mn >= 12) & (np.arange(R) > 6) & (np.arange(R) < R - 6))
                if len(t) == 0: continue
                t = t[np.r_[True, np.diff(t) > 2]]
                for r in t:
                    a, b = np.searchsorted(yb, [r - 2.5, r + 3.5])
                    if b <= a: continue
                    q = side * px[a:b]; ext = q.max() - e[r]; beyond = int((q > e[r] + 4).sum()); o.append((ext, e[r] - mn[r], ph[r] - pl[r], beyond, wt, mo, len(p), w["prob"][k]))
    return np.array(o, np.float32).reshape(-1, 8)
if __name__ == "__main__":
    with get_context("fork").Pool(9) as pool: D = np.concatenate(pool.map(one, sorted(V.KM), chunksize=4))
    np.save("/workspace/scratch/fx/tips.npy", D); e = D[:, 0]; print(len(D), "tips (prominence >= 12 px) | annotation beyond our tip by > 4 px:", round(float((e > 4).mean()), 4), "| > 6:", round(float((e > 6).mean()), 4), "| > 8:", round(float((e > 8).mean()), 4), "| > 12:", round(float((e > 12).mean()), 4), "| > 24:", round(float((e > 24).mean()), 4), "| short by > 4:", round(float((e < -4).mean()), 4)); print("quantiles of the difference", np.round(np.quantile(e, [.01, .05, .25, .5, .75, .9, .95, .99]), 1).tolist()); print("recall lost beyond our tips (annotated points > 4 px outside): first-order", round(float((.5 * D[:, 3] * D[:, 4]).sum()), 3), "pt")
    for nm, c, b in (("prominence", 1, [12, 20, 40, 80, 160, 1e9]), ("width of the run", 2, [0, 4, 12, 24, 60, 1e9]), ("mode", 5, [-.5, .5, 1.5, 2.5, 3.5, 4.5])):
        print(nm, " | ".join(f"({a:g},{z:g}]: n {int(m.sum())} P(>4) {float((e[m] > 4).mean()):.3f} P(4-10) {float(((e[m] > 4) & (e[m] <= 10)).mean()):.3f}" for a, z in zip(b[:-1], b[1:]) for m in [(D[:, c] > a) & (D[:, c] <= z)] if m.any()))
