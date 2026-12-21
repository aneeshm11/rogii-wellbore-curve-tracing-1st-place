"""Where do identity swaps happen?  For predicted points that lie on ANOTHER annotated curve (> 4 px from their own,
<= 4 px from another): how far is the pair's own annotated curve from that other curve in the same row? If the two
annotated strands are far apart there, the model left a clearly separate curve (fixable); if they are within a few px,
the strands are indistinguishable at this resolution (noise)."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, imio, data
import stage2
PRED, TAB, COL, TAU = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
BINS = np.array([0, 4, 6, 8, 12, 16, 24, 40, 1e9])

def xat(pts, ys):
    """x of a curve at the given rows (nearest point in y), nan where the curve has no point within 3 rows."""
    o = np.argsort(pts[:, 1]); py = pts[o, 1]; px = pts[o, 0]
    j = np.clip(np.searchsorted(py, ys), 1, len(py) - 1)
    j = np.where(np.abs(py[j - 1] - ys) <= np.abs(py[j] - ys), j - 1, j)
    return np.where(np.abs(py[j] - ys) <= 3, px[j], np.nan)

def one(a):
    wid, g = a
    try:
        m = mt.M()
        ws = {w["ya"]: w for w in infer.load_dump(f"{PRED}/{wid}.npz")}
        curves, zone = imio.load_ann(wid); zone = np.asarray(zone, float)
        G_all = m._Parts(mt.to_arrays(curves))
        km = {(int(r.ya), int(r.k)): float(getattr(r, COL)) for r in g.itertuples()}
        H = np.zeros((3, len(BINS) - 1)); tot = np.zeros(3)             # rows: all windows, 9+ curves, < 9 curves ; weights = score weight of the points
        wins = [(int(ya), zc) for ya, zc in mt.windows(zone)]
        nsc = sum(1 for ya, zc in wins if G_all.window(zc))
        for ya, zc in wins:
            G = G_all.window(zc)
            if len(G) < 2: continue
            w = ws.get(ya); P = []
            if w is not None:
                for k in range(len(w["prob"])):
                    if km.get((ya, k), 0.0) < TAU: continue
                    parts = stage2.decode(w, k)
                    arr = mt.to_arrays([parts]) if parts else None
                    if not arr: continue
                    c = m._prepare_sampled([m._Sampled(*m._sample_curve(arr[0]))], zc)
                    if c is not None: P.append(c)
            if not P: continue
            F, prec, rec = mt.f_matrix(G, P); Ft = np.where(F >= 0.5, F, 0.0)
            r, c = linear_sum_assignment(-Ft); ok = Ft[r, c] >= 0.5
            n_pairs = int(ok.sum()); den = n_pairs + 0.5 * (len(G) - n_pairs) + 0.5 * (len(P) - n_pairs)
            for i, j in zip(r[ok], c[ok]):
                pp, gp = P[i].pts, G[j].pts
                far = ~np.isfinite(cKDTree(gp).query(pp, distance_upper_bound=4.0 + 1e-9)[0])
                if not far.any(): continue
                og = np.concatenate([G[x].pts for x in range(len(G)) if x != j])
                d2, idx = cKDTree(og).query(pp[far], distance_upper_bound=4.0 + 1e-9)
                sw = np.isfinite(d2)
                if not sw.any(): continue
                q = pp[far][sw]
                own_x = xat(gp, q[:, 1])
                sep = np.abs(own_x - og[idx[sw], 0])                         # distance between the own strand and the strand the point sits on
                sep = np.where(np.isnan(own_x), 1e8, sep)                    # own strand absent in that row (gap): counted in the last bin
                wgt = 1.0 / len(pp) / den / nsc                               # ~ what one point is worth in the well's score (through precision)
                h = np.histogram(sep, BINS)[0] * wgt
                H[0] += h; H[1 if len(G) >= 9 else 2] += h
        return wid, H
    except Exception:
        import traceback
        return wid, traceback.format_exc()[-300:]

if __name__ == "__main__":
    t0 = time.time()
    d = pd.read_parquet(TAB, columns=["id", "ya", "k", COL])
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, [(wid, g) for wid, g in d.groupby("id")], chunksize=2)
    bad = [r for r in res if isinstance(r[1], str)]
    if bad: print("errors", len(bad), bad[0][1])
    W = data.wells_table().set_index("id"); P_ = data.TEST_MODE_P; nmode = W[W.part == "b12"]["mode"].value_counts()
    Hs = np.sum([r[1] * P_[W.loc[r[0], "mode"]] / nmode[W.loc[r[0], "mode"]] for r in res if not isinstance(r[1], str)], 0)
    lab = ["<4", "4-6", "6-8", "8-12", "12-16", "16-24", "24-40", ">40 / own strand absent"]
    for name, h in (("all windows with >= 2 curves", Hs[0]), ("9+ curves", Hs[1]), ("2-8 curves", Hs[2])):
        print(f"{name}: swapped predicted length by separation of the two annotated strands in that row (px) - share of the swap mass")
        print("    " + " | ".join(f"{l}: {v / h.sum():.2f}" for l, v in zip(lab, h)))
    print(f"done {time.time() - t0:.0f}s")
