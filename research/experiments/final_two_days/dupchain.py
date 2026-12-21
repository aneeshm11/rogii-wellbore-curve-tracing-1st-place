"""12-19: coincident annotated curves (dup-oracle cases) by GT-curve history through the well: is the missed annotation
paired in OTHER windows of the well (-> the two curves separate somewhere: detectable by chain logic) or never?
Stroke-free j256 frame, per-mode tables (same frame as oracles.py)."""
import sys, os, math
sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
import variants_g1 as V
L = V.L; M = L.official(); TAU = M.TAU
GT, ZONE = {}, {}
DEC = dict(L.DEC); DEC.update({"max_jump": 256.0, "max_gap": 8})


def fmat(P, G):
    n_p, n_g = len(P), len(G); F = np.zeros((n_p, n_g))
    if not n_p or not n_g:
        return F
    pb = np.array([c.bbox for c in P]); gb = np.array([c.bbox for c in G])
    near = ((pb[:, None, 0] <= gb[None, :, 2] + TAU) & (pb[:, None, 2] >= gb[None, :, 0] - TAU) & (pb[:, None, 1] <= gb[None, :, 3] + TAU) & (pb[:, None, 3] >= gb[None, :, 1] - TAU))
    for i, j in zip(*np.nonzero(near)):
        dp, _ = G[j].tree.query(P[i].pts, distance_upper_bound=TAU + 1e-9); pr = float(np.isfinite(dp).mean())
        if pr == 0.0:
            continue
        dg, _ = P[i].tree.query(G[j].pts, distance_upper_bound=TAU + 1e-9); rc = float(np.isfinite(dg).mean())
        F[i, j] = 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc)
    return F


def one(wid):
    ws = L.windows_of(wid, V.KM[wid])
    per = [L.wc_ident(w, **DEC) for w in ws]
    curves, where = L.pack_ident(per)
    pred = M._parse_curves(L.mt.curves_to_json(curves, ndigits=1), ValueError, "pred") if curves else []
    gt = GT[wid]; zone = ZONE[wid]
    G_all, P_all = M._Parts(gt), M._Parts(pred)
    ch = M.WINDOW; rows = []
    for ya in np.arange(math.floor(zone[:, 1].min() / ch) * ch, zone[:, 3].max(), ch):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + ch); zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        gi_c = np.flatnonzero((G_all.ymax >= zc[:, 1].min()) & (G_all.ymin <= zc[:, 3].max()))
        G, gidx = [], []
        for i in gi_c:
            c = M._prepare_sampled([G_all.curves[i]], zc)
            if c is not None:
                G.append(c); gidx.append(int(i))
        if not G:
            continue
        pi_c = np.flatnonzero((P_all.ymax >= zc[:, 1].min()) & (P_all.ymin <= zc[:, 3].max())) if len(pred) else []
        P, pidx = [], []
        for i in pi_c:
            c = M._prepare_sampled([P_all.curves[i]], zc)
            if c is not None:
                P.append(c); pidx.append(int(i))
        F = fmat(P, G); Fm = np.where(F >= 0.5, F, 0.0)
        if len(P):
            r, c = linear_sum_assignment(-Fm); ok = Fm[r, c] >= 0.5
        else:
            r = c = np.zeros(0, int); ok = np.zeros(0, bool)
        pg = {int(b): int(a) for a, b in zip(r[ok], c[ok])}
        for j, gi in enumerate(gidx):
            if j in pg:
                rows.append(dict(id=wid, ya=int(ya), gi=gi, state="paired", pi=pidx[pg[j]], F=float(F[pg[j], j]), cover=-1, coverF=0.0, glen=len(G[j].pts)))
            else:
                best = int(np.argmax(F[:, j])) if len(P) else -1
                bf = float(F[best, j]) if best >= 0 else 0.0
                paired_p = set(pg.values())
                st = "dup" if (bf >= 0.5 and best in paired_p) else ("near" if 0.2 <= bf < 0.5 else "missed")
                rows.append(dict(id=wid, ya=int(ya), gi=gi, state=st, pi=-1, F=0.0, cover=pidx[best] if best >= 0 else -1, coverF=bf, glen=len(G[j].pts)))
    return rows


if __name__ == "__main__":
    sol = L.sol_b12()
    for wid, cv, z in zip(sol.id, sol.curves, sol.zone):
        GT[wid] = M._parse_curves(cv, ValueError, "gt"); ZONE[wid] = np.asarray(M._parse_zone(z), float)
    wids = sorted(GT)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, wids, chunksize=2)
    T = pd.DataFrame([r for rr in res for r in rr]); T.to_parquet("/workspace/scratch/fx/dupchain.parquet")
    nw = T.groupby("id").ya.nunique(); T["wt"] = 1.0 / T.id.map(nw) / T.id.nunique() * 100
    print("curve-windows", len(T), T.state.value_counts().to_dict())
    g = T.groupby(["id", "gi"]).agg(nwin=("ya", "size"), paired=("state", lambda s: (s == "paired").sum()), dup=("state", lambda s: (s == "dup").sum()),
                                    near=("state", lambda s: (s == "near").sum()), missed=("state", lambda s: (s == "missed").sum())).reset_index()
    d = g[g.dup > 0]
    print("annotated curves with >= 1 dup window:", len(d), "| dup windows", int(d.dup.sum()))
    d = d.assign(cls=np.where(d.paired == 0, "never paired", np.where(d.paired >= d.dup, "paired in more windows than dup", "paired in fewer windows than dup")))
    print(d.groupby("cls").agg(curves=("gi", "size"), dup_windows=("dup", "sum"), paired_windows=("paired", "sum"), nwin=("nwin", "sum")).to_string())
    print("dup windows by the curve's share of dup windows (dup / nwin):"); d["sh"] = pd.cut(d.dup / d.nwin, [0, 0.1, 0.25, 0.5, 0.9, 1.0]); print(d.groupby("sh", observed=True).dup.agg(["size", "sum"]).to_string())
    # same for missed / near
    for st in ("near", "missed"):
        e = g[g[st] > 0]; print(f"annotated curves with >= 1 '{st}' window: {len(e)} | windows {int(e[st].sum())} | of them in curves that are paired in >= half of their windows: {int(e[st][e.paired >= 0.5 * e.nwin].sum())} | never paired: {int(e[st][e.paired == 0].sum())}")
