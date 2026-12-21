"""Diagnostic: are never-proposed annotated curves present BELOW the dump floor (0.05)?
d10_cst re-dumped on 45 b12 wells with keep_p 0.001 (runs/d10_cst/pred_flow). For every never-proposed curve-window
(class 'none' in dc/missfeat_b12.parquet) the best F of any low-floor candidate and that candidate's own class score.
  SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 LOG=... bash cpu.sh 8 low_floor.py"""
import sys, math, time
sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
import variants_g1 as V
import miss_cov as MC
from lib import infer

M = V.L.official()
PRED = sys.argv[1] if len(sys.argv) > 1 else "/workspace/rogii/work/runs/d10_cst/pred_flow"
D = pd.read_parquet("/workspace/scratch/g1/dc/missfeat_b12.parquet")
ids = pd.read_parquet(sys.argv[2] if len(sys.argv) > 2 else "/workspace/scratch/plan/flow45_ids.parquet").id.tolist()
NONE = D[(D.cls == "none") & D.id.isin(ids)]
SOL = V.L.sol_b12().set_index("id")


def one(wid):
    zone = np.asarray(M._parse_zone(SOL.loc[wid, "zone"]), float); gt = M._parse_curves(SOL.loc[wid, "curves"], ValueError, "gt")
    ws = infer.load_dump(f"{PRED}/{wid}.npz")
    cands = []
    for w in ws:
        for c in V.L.wc_ident(w, tau=0.0, **MC.DEC):
            cands.append((c["parts"], c["s"]))
    A_all = M._Parts([p for p, _ in cands]) if cands else None; A_s = np.array([s for _, s in cands])
    G_all = M._Parts(gt); out = []
    for r in NONE[NONE.id == wid].itertuples():
        ya = int(r.ya); zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + M.WINDOW); zc = zc[zc[:, 3] > zc[:, 1]]
        G = G_all.window(zc); g = G[int(r.j)]
        cand = []; cs = []
        if A_all is not None:
            yb0, yb1 = zc[:, 1].min(), zc[:, 3].max()
            for i, sp in enumerate(A_all.curves):
                if A_all.ymax[i] < yb0 or A_all.ymin[i] > yb1:
                    continue
                cc = M._prepare_sampled([sp], zc)
                if cc is not None:
                    cand.append(cc); cs.append(A_s[i])
        F = MC.fmat(cand, [g])
        if len(cand):
            ib = int(np.argmax(F[:, 0])); out.append((wid, ya, int(r.j), float(F[ib, 0]), float(cs[ib]), float(r.ink), len(cand)))
        else:
            out.append((wid, ya, int(r.j), 0.0, np.nan, float(r.ink), 0))
    return out


if __name__ == "__main__":
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, sorted(set(NONE.id)), chunksize=1)
    X = pd.DataFrame([r for rr in res for r in rr], columns=["id", "ya", "j", "bestF", "prob", "ink", "n_cand"])
    X.to_parquet(sys.argv[3] if len(sys.argv) > 3 else "/workspace/scratch/g1/dc/low_floor.parquet")
    X["found"] = X.bestF >= 0.5
    X["pb"] = pd.cut(X.prob, [-0.001, 0.005, 0.01, 0.02, 0.05, 0.2, 1.01])
    X["dash"] = (X.ink >= 0.3) & (X.ink < 0.8)
    print(f"never-proposed curve-windows {len(X)} in {X.id.nunique()} wells | {time.time() - t0:.0f}s")
    print(f"a low-floor candidate reaches F >= 0.5: {X.found.mean():.3f} (dashed-like {X[X.dash].found.mean():.3f}, n {int(X.dash.sum())}; solid {X[~X.dash & (X.ink >= 0.8)].found.mean():.3f})")
    print("found ones by the candidate's class score:"); print(X[X.found].groupby("pb", observed=True).size().to_string())
    print("best F distribution:", X.bestF.describe().round(3).to_dict())
