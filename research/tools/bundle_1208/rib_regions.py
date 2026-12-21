"""Bundle regions from PREDICTIONS (what the test set allows): per window, candidates with prob >= PMIN and >= 50 mask
rows; two candidates are tied when they share >= 50 mask rows and their median distance there is <= 24 px; a group of
>= 3 tied candidates is a bundle; region = its extent +- 24 px, 40..352 px wide (as in the training table).
  bash cpu.sh 8 rib_regions.py <pred_dir> <out.parquet> [PMIN=0.25]"""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import infer
PRED, OUT = sys.argv[1], sys.argv[2]; PMIN = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25
MING = int(os.environ.get("MIN_GROUP", 3))               # smallest group of tied candidates that makes a region (3 = bundles; 2 = also pairs of close curves)

def regions_of(w, pmin=PMIN):
    out = []
    n = len(w["prob"])
    if n < MING: return out
    lo = w["lo"].astype(np.float32); hi = w["hi"].astype(np.float32); pp = lo >= 0
    sel = np.flatnonzero((w["prob"] >= pmin) & (pp.sum(1) >= 50))
    if len(sel) < MING: return out
    lo = lo[sel]; hi = hi[sel]; pp = pp[sel]; c = lo + hi + 0.5; K = len(sel); lab = np.arange(K)
    for i in range(K):
        both = pp[i][None] & pp[i + 1:]
        if both.shape[0] == 0: continue
        nb = both.sum(1); d = np.where(both, np.abs(c[i][None] - c[i + 1:]), np.nan)
        with np.errstate(all="ignore"):
            med = np.nanmedian(d, 1)
        for j in np.flatnonzero((nb >= 50) & (med <= 24)):
            a, b = lab[i], lab[i + 1 + j]
            if a != b: lab[lab == b] = a
    for g in np.unique(lab):
        mem = np.flatnonzero(lab == g)
        if len(mem) < MING: continue
        L = float(np.where(pp[mem], 2 * lo[mem], 1e9).min()) - 24; R = float(np.where(pp[mem], 2 * hi[mem] + 1, -1e9).max()) + 24
        x0 = int(np.floor(L)); x1 = int(np.ceil(R))
        out.append(dict(ya=int(w["ya"]), x0=x0, x1=x1, strands=len(mem), ok=bool(40 <= x1 - x0 <= 352), members=sel[mem].astype(np.int32).tolist()))
    return out

def one(wid):
    try:
        out = []
        for w in infer.load_dump(f"{PRED}/{wid}.npz"):
            for r in regions_of(w):
                r["id"] = wid; out.append(r)
        return out
    except Exception as e:
        return [dict(id=wid, ya=-1, x0=0, x1=0, strands=0, ok=False, members=[], err=repr(e)[:150])]

if __name__ == "__main__":
    t0 = time.time(); ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=4)
    d = pd.DataFrame([r for rr in res for r in rr]); bad = d[d.ya < 0]; d = d[d.ya >= 0].reset_index(drop=True)
    d["W"] = 3 * (d.x1 - d.x0); d.to_parquet(OUT)
    k = d[d.ok]
    print(f"{len(ids)} wells | regions {len(d)} in {d.id.nunique()} wells | usable (40..352 px) {len(k)} in {k.id.nunique()} wells | too wide {int((d.x1 - d.x0 > 352).sum())} | errors {len(bad)} | strands median {k.strands.median()} | width quantiles 50/90 {np.quantile(k.x1 - k.x0, [.5, .9]).tolist()} | {time.time() - t0:.0f}s")
    if len(bad): print(bad.err.head(2).tolist())
