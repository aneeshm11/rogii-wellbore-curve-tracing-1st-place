"""Spurious predictions by how much of their window length lies inside the zone (beside-zone pokes vs in-zone curves).
For every window: predicted curves that count (>= 50 px in the zone) and are unpaired; in-zone share = counted in-zone
points / all points of that curve in the window's depth range. Loss attributable = 1 / (G + K) per spurious curve.
  SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=... bash cpu.sh 8 spur_edge.py '<spec json>'
"""
import sys, json, math, time
sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd
from multiprocessing import get_context
import variants_g1 as V
import decomp2 as D

M = V.L.official()
TAU = M.TAU


def one(wid):
    _, js, nv = V.build(wid)
    pred = M._parse_curves(js, ValueError, "pred")
    gt = D.GT[wid]; zone = D.ZONE[wid]
    G_all, P_all = M._Parts(gt), M._Parts(pred)
    out = []
    ch = M.WINDOW
    for ya in np.arange(math.floor(zone[:, 1].min() / ch) * ch, zone[:, 3].max(), ch):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + ch)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        G = G_all.window(zc)
        if not G:
            continue
        P = []; share = []; xr = []
        yb0, yb1 = zc[:, 1].min(), zc[:, 3].max()
        for sp in P_all.curves:
            c = M._prepare_sampled([sp], zc)
            if c is None:
                continue
            lo, hi = np.searchsorted(sp.ys, yb0, "left"), np.searchsorted(sp.ys, yb1, "right")
            n_win = max(1, hi - lo)
            P.append(c); share.append(len(c.pts) / n_win)
        if not P:
            continue
        # pairing exactly as the metric (pair-wise F, Hungarian, F >= 0.5)
        pb = np.array([c.bbox for c in P]); gb = np.array([c.bbox for c in G])
        near = ((pb[:, None, 0] <= gb[None, :, 2] + TAU) & (pb[:, None, 2] >= gb[None, :, 0] - TAU)
                & (pb[:, None, 1] <= gb[None, :, 3] + TAU) & (pb[:, None, 3] >= gb[None, :, 1] - TAU))
        F = np.zeros((len(P), len(G)))
        for i, j in zip(*np.nonzero(near)):
            F[i, j] = M._pair_f(P[i], G[j])
        from scipy.optimize import linear_sum_assignment
        r, c = linear_sum_assignment(-F); ok = F[r, c] >= M.PAIR_F_MIN; paired = set(r[ok].tolist())
        den = len(G) + len(P)
        for i in range(len(P)):
            if i not in paired:
                out.append((wid, int(ya), share[i], len(P[i].pts), 1.0 / den, len(G), len(P)))
    return out


if __name__ == "__main__":
    spec = json.loads(sys.argv[1]); V.SPEC = spec
    sol = V.L.sol_b12()
    for wid, cv, z in zip(sol.id, sol.curves, sol.zone):
        D.GT[wid] = M._parse_curves(cv, ValueError, "gt"); D.ZONE[wid] = np.asarray(M._parse_zone(z), float)
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, sorted(V.KM), chunksize=1)
    S = pd.DataFrame([r for rr in res for r in rr], columns=["id", "ya", "share", "n_in", "loss", "G", "K"])
    S.to_parquet("/workspace/scratch/g1/dc/spur_edge.parquet")
    nwin = 14650; nwell = S.id.nunique()
    # loss in pt of the final score: per window loss / windows of the well / wells
    from lib import data
    w = data.wells_table().set_index("id")
    win_per_well = pd.read_parquet("/workspace/scratch/g1/dc/j512_tax.parquet").groupby("id").size()
    S["pt"] = S.loss / win_per_well.reindex(S.id).values / 415 * 100
    S["sb"] = pd.cut(S.share, [0, 0.1, 0.25, 0.5, 0.75, 0.95, 1.01])
    print(f"spurious {len(S)} in {nwell} wells | total {S.pt.sum():.3f} pt (plain) | {time.time() - t0:.0f}s")
    print(S.groupby("sb", observed=True).agg(n=("pt", "size"), pt=("pt", "sum"), n_in=("n_in", "median")).round(3).to_string())
