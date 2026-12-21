"""kept curves that reach the border of a window while nothing is kept on the other side at the same place: what does the annotation say there?   breaks.py  (held-out frame)"""
import sys, math; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import rowdiag as D
V, L, M = D.V, D.L, D.M; TOL, ED = 14.0, 6                                                       # px sideways (plus slope), rows (x2 px) from the border
def ends(w):
    """candidate k -> (reaches top, x there, reaches bottom, x there)"""
    out = {}
    for k in np.flatnonzero(w["prob"] >= .005):
        lo, hi = w["lo"][k].astype(float), w["hi"][k].astype(float); r = np.flatnonzero(lo >= 0)
        if len(r) < 12: continue
        a, b = r[0], r[-1]; R = len(lo); out[int(k)] = (a <= ED, (2 * lo[a] + .5, 2 * hi[a] + 1.5), b >= R - 1 - ED, (2 * lo[b] + .5, 2 * hi[b] + 1.5), float(w["prob"][k]), len(r))
    return out
near = lambda p, q: max(0.0, max(p[0] - q[1], q[0] - p[1])) <= TOL
def one(wid):
    ws = sorted(L.windows_of(wid, V.KM[wid]), key=lambda w: int(w["ya"])); G_all = M._Parts(M._parse_curves(S[wid][0], ValueError, "gt")); zone = np.asarray(M._parse_zone(S[wid][1]), float); E = [ends(w) for w in ws]; out = []; nw = len(ws)
    gp = np.concatenate([c.pts for c in G_all.curves]); go = np.argsort(gp[:, 1]); gy = gp[go, 1]; gx = gp[go, 0]
    def gt_at(x, y0, y1):                                                                        # share of rows y0..y1 in which an annotated curve passes within 25 px of x
        i, j = np.searchsorted(gy, [y0, y1]); m = np.abs(gx[i:j] - x) <= 25; return len(np.unique(np.rint(gy[i:j][m]))) / max(1.0, y1 - y0)
    for i in range(nw - 1):
        if int(ws[i + 1]["ya"]) != int(ws[i]["ya"]) + 1600: continue
        yb = int(ws[i + 1]["ya"]); inz = [(a[0], a[2]) for a in zone if a[1] < yb - 60 and a[3] > yb + 60]; up = {k: e for k, e in E[i].items() if e[2]}; dn = {k: e for k, e in E[i + 1].items() if e[0]}
        for side, A, B, ya in ((0, dn, up, int(ws[i]["ya"])), (1, up, dn, yb)):                   # side 0: the curve exists below the border, is it there above?
            for k, e in A.items():
                if e[4] < .35: continue
                x = e[1] if side == 0 else e[3]; xc = (x[0] + x[1]) / 2; c = [(q[4], kk) for kk, q in B.items() if near(x, q[3] if side == 0 else q[1])]
                if any(p >= .35 for p, _ in c): continue
                z = any(a <= xc <= b for a, b in inz); g_own = gt_at(xc, yb, yb + 60) if side == 0 else gt_at(xc, yb - 60, yb); g_oth = gt_at(xc, yb - 60, yb) if side == 0 else gt_at(xc, yb, yb + 60); best = max(c, default=(0., -1)); out.append((wid, yb, side, k, e[4], e[5], best[0], best[1], z, g_own, g_oth, nw, xc, ya))
    return out
if __name__ == "__main__":
    S = {i: (c, z) for i, c, z in L.sol_b12()[["id", "curves", "zone"]].itertuples(index=False)}
    with get_context("fork").Pool(9) as pool: r = [x for a in pool.map(one, sorted(w for w in V.KM if w in S), chunksize=2) for x in a]
    d = pd.DataFrame(r, columns=["id", "yb", "side", "k", "p", "rows", "p_other", "k_other", "zone", "gt_own", "gt_other", "nw", "x", "ya"]); d.to_parquet("/workspace/scratch/fx/brk/breaks.parquet"); z = d[d.zone]; print("breaks at window borders:", len(d), "| inside the zone:", len(z), "in", z.id.nunique(), "wells"); z = z.assign(own=z.gt_own > .5, oth=z.gt_other > .5, has=pd.cut(z.p_other, [-1, 0, .05, .15, .35]), pk=pd.cut(z.p, [.34, .6, .9, .97, 1.01])); print("annotated on (own side, other side):"); print(z.groupby(["own", "oth"]).size().to_string()); print(z.groupby(["has"], observed=True).agg(n=("oth", "size"), other_annotated=("oth", "mean"), own_annotated=("own", "mean")).round(3).to_string()); print(z.groupby(["pk"], observed=True).agg(n=("oth", "size"), other_annotated=("oth", "mean"), own_annotated=("own", "mean")).round(3).to_string()); b = z[z.own & z.oth]; print("missed on the other side:", len(b), "value if found", round((100 * .5 / b.nw / 415 / 4).sum(), 3), "pt (at 4 curves per window)"); s = z[~z.own & ~z.oth]; print("annotated on neither side:", len(s))
