"""12-19: where the annotated points missed by a paired kept curve are, and who covers them (first order, plain pt of the final score).
Coverage is tested against the row intervals (2 px rows, +-4 px): a = any matched source path (12), o = another kept candidate of the window, d = a dropped
candidate of the production table, n = nobody; split by whether the kept curve has the row ("dev") or lacks it ("abs")."""
import sys, os, math, time
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd
from multiprocessing import get_context
import variants_g1 as V
L = V.L; M = L.official(); ALT = "/workspace/scratch/fx/alt12"
PAIR = pd.read_parquet("/workspace/scratch/fx/rd/pairs.parquet"); PAIR = {w: g for w, g in PAIR.groupby("id")}; SOL = {i: (c, z) for i, c, z in L.sol_b12()[["id", "curves", "zone"]].itertuples(index=False)}


def cov(lo, hi, r, x, tol=4.0):
    """points (row r, x px) within tol px of the interval of one path in rows r-2..r+2"""
    out = np.zeros(len(r), bool); R = len(lo)
    for d in (-2, -1, 0, 1, 2):
        q = np.clip(r + d, 0, R - 1); l, h = lo[q], hi[q]; ok = l >= 0; out |= ok & (x >= 2 * l - tol) & (x <= 2 * h + 1 + tol)
    return out


def one(wid):
    g = PAIR.get(wid)
    if g is None: return []
    G_all = M._Parts(M._parse_curves(SOL[wid][0], ValueError, "gt")); zone = np.asarray(M._parse_zone(SOL[wid][1]), float); z = np.load(f"{ALT}/{wid}.npz"); ix = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(z["ya"], z["k"]))}; AL, AH = z["lo"], z["hi"]
    ws = {int(w["ya"]): w for w in L.windows_of(wid, V.KM[wid])}; nw = len(ws); out = []
    for ya, gg in g.groupby("ya"):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = G_all.window(zc); w = ws[int(ya)]; kept = np.flatnonzero(w["prob"] >= 0.35); drop = np.flatnonzero((w["prob"] < 0.35) & (w["prob"] >= 0.02))
        for q in gg.itertuples():
            p = G[int(q.gi)].pts; r = np.clip(((p[:, 1] - ya) / 2).astype(int), 0, w["lo"].shape[1] - 1); x = p[:, 0]; lo = w["lo"][q.k].astype(int); hi = w["hi"][q.k].astype(int); m = ~cov(lo, hi, r, x); n = len(p)
            if not m.any(): continue
            r, x = r[m], x[m]; ab = lo[r] < 0; i = ix.get((int(ya), int(q.k))); sup = np.zeros(len(r), int)
            if i is not None:
                for j in range(AL.shape[1]): sup += cov(AL[i, j].astype(int), AH[i, j].astype(int), r, x)
            o = np.zeros(len(r), bool); d = np.zeros(len(r), bool)
            for k in kept:
                if k != q.k: o |= cov(w["lo"][k].astype(int), w["hi"][k].astype(int), r, x)
            for k in drop: d |= cov(w["lo"][k].astype(int), w["hi"][k].astype(int), r, x)
            c = np.where(sup > 0, 0, np.where(o, 1, np.where(d, 2, 3))); wt = 100.0 / (415 * nw * max(1, q.n_g)) / n / 2
            for kind in (0, 1):
                for cc in range(4): out.append((kind, cc, float(((ab == (kind == 1)) & (c == cc)).sum() * wt)))
            for s in range(1, 13): out.append((2, s, float((sup == s).sum() * wt)))
    return out


if __name__ == "__main__":
    t0 = time.time()
    with get_context("fork").Pool(9) as pool: r = pool.map(one, sorted(V.KM), chunksize=2)
    d = pd.DataFrame([x for a in r for x in a], columns=["kind", "c", "pt"]).groupby(["kind", "c"]).pt.sum()
    names = ["one of our 12 models traces it", "only under another kept curve (swap)", "only under a dropped candidate", "nobody"]
    print(f"missed annotated stretches inside pairs, first-order points of the final score: total {d[0].sum() + d[1].sum():.3f} pt | {time.time() - t0:.0f}s")
    for kind, nm in ((1, "rows the kept curve lacks"), (0, "rows where it runs elsewhere")): print(f"  {nm}: {d[kind].sum():.3f} pt = " + " | ".join(f"{names[c]} {d[kind][c]:.3f}" for c in range(4)))
    print("  by number of models that trace the missed stretch:", {s: round(float(d[2][s]), 3) for s in range(1, 13)})
