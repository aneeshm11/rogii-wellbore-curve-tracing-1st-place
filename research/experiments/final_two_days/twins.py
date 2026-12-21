"""For the dup-oracle cases (a missed annotation covered by an already paired prediction): is there a dropped TWIN candidate
(any fused score) running with the paired candidate, and what is its score? Also: twins among kept candidates (dedup side)."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/g1")
from multiprocessing import get_context
import variants_g1 as V
L = V.L
X = "/workspace/scratch/fx"
D = pd.read_parquet(f"{X}/or_dups.parquet")
DK = {wid: g for wid, g in D.groupby("id")}


def twin_of(lo, hi, k, tol_cells=2.0):
    """for candidate k: every other candidate's share of ITS rows lying within tol of k's interval, and share of k's rows covered"""
    pres = lo >= 0
    lk, hk, pk = lo[k], hi[k], pres[k]
    d = np.maximum(0.0, np.maximum(lo - hk[None], lk[None] - hi))
    near = pres & pk[None] & (d <= tol_cells)
    own = near.sum(1) / np.maximum(1, pres.sum(1))          # share of the other candidate's rows that run with k
    cov = near.sum(1) / max(1, pk.sum())                    # share of k's rows covered by the other
    own[k] = 0; cov[k] = 0
    return own, cov


def one(wid):
    ws = L.windows_of(wid, V.KM[wid]); out = []
    g = DK.get(wid)
    for w in ws:
        sc = w["prob"]; n = len(sc)
        if n < 2:
            continue
        lo = w["lo"].astype(np.float32); hi = w["hi"].astype(np.float32)
        dupk = set(g.k[g.ya == w["ya"]].tolist()) if g is not None else set()
        kept = np.flatnonzero(sc >= 0.35)
        for k in kept:
            own, cov = twin_of(lo, hi, int(k))
            tw = np.flatnonzero((own >= 0.8) & (cov >= 0.5))
            best_drop = max([float(sc[t]) for t in tw if sc[t] < 0.35], default=-1.0)
            n_kept_tw = int(sum(1 for t in tw if sc[t] >= 0.35))
            out.append((wid, int(w["ya"]), int(k), float(sc[k]), int(k in dupk), len(tw), best_drop, n_kept_tw))
    return out


if __name__ == "__main__":
    ids = sorted(V.KM)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    T = pd.DataFrame([r for rr in res for r in rr], columns=["id", "ya", "k", "s", "is_dup_case", "n_twin", "best_dropped_twin", "n_kept_twin"])
    T.to_parquet(f"{X}/twins.parquet")
    d = T[T.is_dup_case == 1]; o = T[T.is_dup_case == 0]
    print(f"kept candidates {len(T)} | dup-oracle cases found among them {len(d)} (of {len(D)})")
    print("dup cases: a dropped twin exists for %.3f | its fused score: >=0.2 %.3f, 0.1-0.2 %.3f, 0.05-0.1 %.3f, <0.05 %.3f | already has a KEPT twin %.3f" % (
        (d.best_dropped_twin >= 0).mean(), (d.best_dropped_twin >= 0.2).mean(), ((d.best_dropped_twin >= 0.1) & (d.best_dropped_twin < 0.2)).mean(),
        ((d.best_dropped_twin >= 0.05) & (d.best_dropped_twin < 0.1)).mean(), ((d.best_dropped_twin >= 0) & (d.best_dropped_twin < 0.05)).mean(), (d.n_kept_twin > 0).mean()))
    print("other kept candidates: a dropped twin exists for %.3f | >=0.2 %.3f, 0.1-0.2 %.3f, 0.05-0.1 %.3f | has a kept twin %.3f" % (
        (o.best_dropped_twin >= 0).mean(), (o.best_dropped_twin >= 0.2).mean(), ((o.best_dropped_twin >= 0.1) & (o.best_dropped_twin < 0.2)).mean(),
        ((o.best_dropped_twin >= 0.05) & (o.best_dropped_twin < 0.1)).mean(), (o.n_kept_twin > 0).mean()))
    for thr in (0.25, 0.2, 0.15, 0.1, 0.05):
        a = int((d.best_dropped_twin >= thr).sum()); b = int((o.best_dropped_twin >= thr).sum())
        print(f"  keep dropped twins with score >= {thr}: recovers {a} dup cases, adds {b} twins elsewhere (precision {a / max(1, a + b):.3f})")
