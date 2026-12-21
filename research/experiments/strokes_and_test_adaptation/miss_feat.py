"""Diagnostic: what do annotated curves look like that the first stage never proposes?
Per window of every b12 well: annotated curves G, kept curves (production, j512 decode), all candidates (score >= 0).
Class of each annotated curve-window: paired | dropped (some candidate reaches F >= 0.5) | near (0.2-0.5) | none (< 0.2).
Features: length in the window; bundle share (points within 6 px of ANOTHER annotated curve); ink share (points with an
ink pixel - max over channels of (255 - value) > 100 - within +-2 px); median darkness there; distance to the zone x-edge.
  SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=... bash cpu.sh 8 miss_feat.py <out parquet>"""
import sys, os, math, time
sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
import variants_g1 as V
import miss_cov as MC
from lib import store

M = V.L.official(); TAU = M.TAU
GT = {}; ZONE = {}
DEC = MC.DEC


def one(wid):
    ws = V.L.windows_of(wid, V.KM[wid])
    kept_curves, _ = V.L.pack_ident([V.L.wc_ident(w, **DEC) for w in ws])
    allc = [c["parts"] for w in ws for c in V.L.wc_ident(w, tau=0.0, **DEC)]
    G_all = M._Parts(GT[wid]); K_all = M._Parts(kept_curves) if kept_curves else None; A_all = M._Parts(allc) if allc else None
    zone = ZONE[wid]; out = []
    st = store.open_store(wid)
    ch = M.WINDOW
    for ya in np.arange(math.floor(zone[:, 1].min() / ch) * ch, zone[:, 3].max(), ch):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + ch)
        zc = zc[zc[:, 3] > zc[:, 1]]
        if len(zc) == 0:
            continue
        G = G_all.window(zc)
        if not G:
            continue
        P = K_all.window(zc) if K_all is not None else []
        F = MC.fmat(P, G); paired = set()
        if len(P):
            r, c = linear_sum_assignment(-np.where(F >= 0.5, F, 0.0)); ok = F[r, c] >= 0.5; paired = set(c[ok].tolist())
        cand = []
        if A_all is not None:
            yb0, yb1 = zc[:, 1].min(), zc[:, 3].max()
            for i, sp in enumerate(A_all.curves):
                if A_all.ymax[i] < yb0 or A_all.ymin[i] > yb1:
                    continue
                cc = M._prepare_sampled([sp], zc)
                if cc is not None:
                    cand.append(cc)
        FA = MC.fmat(cand, G)
        # image rows of the window
        y0 = int(max(0, zc[:, 1].min() - 3)); y1 = int(zc[:, 3].max() + 4)
        img = st.rows(y0, y1)
        dark = (255 - img.min(axis=2)).astype(np.int16) if img.size else np.zeros((0, 0), np.int16)
        H_, W_ = dark.shape[:2] if dark.size else (0, 0)
        trees = [g.tree for g in G]
        for j, g in enumerate(G):
            if j in paired:
                cls = "paired"
            else:
                bf = float(FA[:, j].max()) if len(cand) else 0.0
                cls = "dropped" if bf >= 0.5 else ("near" if bf >= 0.2 else "none")
            pts = g.pts
            # bundle share: points within 6 px of another annotated curve
            near_other = np.zeros(len(pts), bool)
            for jj, t in enumerate(trees):
                if jj != j:
                    d, _ = t.query(pts, distance_upper_bound=6.0); near_other |= np.isfinite(d)
            # ink within +-2 px
            ink = np.zeros(len(pts), bool); dk = np.zeros(len(pts))
            if H_:
                yy = np.clip(np.rint(pts[:, 1]).astype(int) - y0, 0, H_ - 1); xx = np.clip(np.rint(pts[:, 0]).astype(int), 0, W_ - 1)
                best = np.zeros(len(pts), np.int16)
                for dy in (-2, -1, 0, 1, 2):
                    for dx in (-2, -1, 0, 1, 2):
                        best = np.maximum(best, dark[np.clip(yy + dy, 0, H_ - 1), np.clip(xx + dx, 0, W_ - 1)])
                ink = best > 100; dk = best
            xe = np.minimum.reduce([np.abs(pts[:, 0] - zc[:, 0].min()), np.abs(pts[:, 0] - zc[:, 2].max())])
            out.append((wid, int(ya), j, cls, len(pts), float(near_other.mean()), float(ink.mean()), float(np.median(dk)),
                        float(np.median(xe)), float(pts[:, 0].std()), len(G)))
    return out


if __name__ == "__main__":
    outp = sys.argv[1]
    sol = pd.read_parquet(os.environ["G1_SOL"]) if os.environ.get("G1_SOL") else V.L.sol_b12()
    for wid, cv, z in zip(sol.id, sol.curves, sol.zone):
        GT[wid] = M._parse_curves(cv, ValueError, "gt"); ZONE[wid] = np.asarray(M._parse_zone(z), float)
    ids = [w for w in sorted(V.KM) if w in GT]
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=1)
    D = pd.DataFrame([r for rr in res for r in rr], columns=["id", "ya", "j", "cls", "n_pts", "bundle", "ink", "dark", "edge", "xstd", "n_g"])
    D.to_parquet(outp)
    print(f"wells {len(ids)} | annotated curve-windows {len(D)} | {time.time() - t0:.0f}s")
    agg = D.groupby("cls").agg(n=("n_pts", "size"), len_med=("n_pts", "median"), bundle=("bundle", "mean"), in_bundle=("bundle", lambda s: (s > 0.5).mean()),
                               ink=("ink", "mean"), no_ink=("ink", lambda s: (s < 0.3).mean()), dark=("dark", "median"), edge_med=("edge", "median"),
                               short=("n_pts", lambda s: (s < 200).mean()), n_g=("n_g", "mean"))
    print(agg.round(3).to_string())
