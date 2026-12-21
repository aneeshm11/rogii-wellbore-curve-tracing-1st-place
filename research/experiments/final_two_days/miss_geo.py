"""12-19: geometry of the annotated points that a paired kept curve misses although it has the row and no source model covers them ("dev / nobody"):
how far beyond the row interval, at a sideways extreme of the annotation (spike tip) or not, on ink or not, wide or thin row (first-order plain pt)."""
import sys, os, time
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd
from multiprocessing import get_context
import recall_miss as Q
V, L, M = Q.V, Q.L, Q.M
from lib import store


def one(wid):
    g = Q.PAIR.get(wid)
    if g is None: return []
    G_all = M._Parts(M._parse_curves(Q.SOL[wid][0], ValueError, "gt")); zone = np.asarray(M._parse_zone(Q.SOL[wid][1]), float); z = np.load(f"{Q.ALT}/{wid}.npz"); ix = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(z["ya"], z["k"]))}; AL, AH = z["lo"], z["hi"]
    ws = {int(w["ya"]): w for w in L.windows_of(wid, V.KM[wid])}; nw = len(ws); out = []; st = store.open_store(wid); H, W = st.shape[:2]
    for ya, gg in g.groupby("ya"):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = G_all.window(zc); w = ws[int(ya)]; ink = None
        for q in gg.itertuples():
            p = G[int(q.gi)].pts; R = w["lo"].shape[1]; r = np.clip(((p[:, 1] - ya) / 2).astype(int), 0, R - 1); x = p[:, 0]; lo = w["lo"][q.k].astype(int); hi = w["hi"][q.k].astype(int); m = ~Q.cov(lo, hi, r, x) & (lo[r] >= 0); n = len(p)
            if not m.any(): continue
            i = ix.get((int(ya), int(q.k))); sup = np.zeros(n, bool)
            if i is not None:
                for j in range(AL.shape[1]): sup[m] |= Q.cov(AL[i, j].astype(int), AH[i, j].astype(int), r[m], x[m])
            m &= ~sup
            if not m.any(): continue
            if ink is None: im = st.rows(int(ya), min(H, int(ya) + 1600)).min(2) < 170; ink = im | np.roll(im, 1, 1) | np.roll(im, -1, 1) | np.roll(im, 1, 0) | np.roll(im, -1, 0)
            wt = 100.0 / (415 * nw * max(1, q.n_g)) / n / 2; l, h = np.full(m.sum(), 1e9), np.full(m.sum(), -1e9)
            for d in (-2, -1, 0, 1, 2):
                s = np.clip(r[m] + d, 0, R - 1); ok = lo[s] >= 0; l = np.where(ok, np.minimum(l, 2 * lo[s]), l); h = np.where(ok, np.maximum(h, 2 * hi[s] + 1), h)
            xm = x[m]; dx = np.where(xm < l, l - xm, np.where(xm > h, xm - h, 0)); idx = np.flatnonzero(m)
            a = np.maximum(0, idx - 40); b = np.minimum(n - 1, idx + 40); tip = ((x[a] - xm) * (x[b] - xm) > 0) & (np.minimum(np.abs(x[a] - xm), np.abs(x[b] - xm)) > 3)
            on = ink[np.clip((p[idx, 1] - ya).astype(int), 0, len(ink) - 1), np.clip(xm.astype(int), 0, W - 1)]; wide = (h - l) > 12
            for e, (u, v) in enumerate(((0, 6), (6, 8), (8, 12), (12, 24), (24, 1e9))):
                s = (dx > u) & (dx <= v)
                for t_ in (0, 1):
                    for o_ in (0, 1):
                        c = float((s & (tip == bool(t_)) & (on == bool(o_))).sum() * wt)
                        if c: out.append((e, t_, o_, c))
    st.close(); return out


if __name__ == "__main__":
    t0 = time.time()
    with get_context("fork").Pool(9) as pool: r = pool.map(one, sorted(V.KM), chunksize=2)
    d = pd.DataFrame([x for a in r for x in a], columns=["band", "tip", "ink", "pt"]); d["band"] = d.band.map(dict(enumerate(["4-6", "6-8", "8-12", "12-24", ">24"])))
    print(f"total {d.pt.sum():.3f} pt | {time.time() - t0:.0f}s"); print(d.pivot_table(index="band", columns=["tip", "ink"], values="pt", aggfunc="sum").reindex(["4-6", "6-8", "8-12", "12-24", ">24"]).round(3).to_string())
