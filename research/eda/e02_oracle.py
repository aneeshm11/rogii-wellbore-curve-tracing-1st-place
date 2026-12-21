"""EDA 02: what the metric rewards. Oracle experiments on batch 12 using only the annotation.

For every well and every official window:
  self      : GT scored against itself (sanity = 1) + the GT/GT F matrix (bundles: off-diagonal F)
  dedup     : GT with near-duplicate curves removed (what a mask-based method that cannot output two copies of the same
              line would get at best), duplicates defined at F >= 0.5 / 0.8 within the window
  nojump_T  : GT with near-horizontal segments longer than T px cut out (curve pieces not joined across the track)
  shift     : GT shifted by (dx, dy)
Outputs a per-window table (parquet) and prints aggregates.
"""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import mt, imio, guard

OUT = "/workspace/rogii/work/eda/out"
os.makedirs(OUT, exist_ok=True)
PART = os.environ.get("PART", "b12")


def assign_score(F, n_g, n_p):
    return mt.M()._assign(np.where(F >= 0.5, F, 0.0), n_g, n_p)


def cut_jumps(curves, T, slope=10.0):
    out = []
    for c in curves:
        parts = []
        for a in c:
            a = np.asarray(a, float)
            if len(a) < 2: continue
            dx = np.abs(np.diff(a[:, 0])); dy = np.abs(np.diff(a[:, 1]))
            cut = np.flatnonzero((dx >= T) & (dx >= slope * np.maximum(dy, 1e-9)))
            s = 0
            for i in cut:
                if i + 1 - s >= 2: parts.append(a[s:i + 1])
                s = i + 1
            if len(a) - s >= 2: parts.append(a[s:])
        if parts: out.append(parts)
    return out


def shift(curves, dx, dy):
    return [[np.asarray(a, float) + np.array([dx, dy]) for a in c] for c in curves]


def one(wid):
    curves, zone = imio.load_ann(wid)
    m = mt.M()
    rows = []
    try:
        det = mt.well_detail(curves, curves, zone)
    except Exception as e:
        return [dict(id=wid, err=repr(e)[:200])]
    off = float(m.score_well(mt.to_arrays(curves), mt.to_arrays(curves), np.asarray(zone, float), False, 1600) or -1)
    variants = {}
    for T in (50, 150, 300):
        variants[f"nojump{T}"] = cut_jumps(curves, T)
    for dx, dy in ((2, 0), (3, 0), (0, 2), (0, 3), (0, 5), (2, 2), (3, 3)):
        variants[f"shift_{dx}_{dy}"] = shift(curves, dx, dy)
    vdet = {k: {d["ya"]: d for d in mt.well_detail(curves, v, zone)} for k, v in variants.items()}
    for d in det:
        F = d["F"]; n = d["n_g"]
        offd = F - np.eye(n) * 2
        mx = offd.max(1) if n > 1 else np.zeros(n) - 1
        r = dict(id=wid, ya=d["ya"], n_g=n, glen=d["glen"], self_score=d["score"], official_well=off,
                 n_dup50=int((mx >= 0.5).sum()), n_dup80=int((mx >= 0.8).sum()), n_dup95=int((mx >= 0.95).sum()))
        for thr in (0.5, 0.8):
            keep = []
            for j in range(n):                      # greedy: keep a curve unless it duplicates one already kept
                if all(F[j, i] < thr for i in keep): keep.append(j)
            sc = assign_score(F[keep, :], n, len(keep))
            r[f"dedup{int(thr * 100)}"] = sc[0]; r[f"nkeep{int(thr * 100)}"] = len(keep)
        for k in variants:
            dd = vdet[k].get(d["ya"])
            r[k] = dd["score"] if dd is not None else 0.0
        rows.append(r)
    return rows


if __name__ == "__main__":
    w = pd.read_parquet("/workspace/rogii/work/ann/wells.parquet")
    ids = w[w.part == PART].id.tolist()
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=4)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_parquet(f"{OUT}/e02_oracle_{PART}.parquet")
    print(len(ids), "wells", len(df), "windows", f"{time.time() - t0:.0f}s")
    if "err" in df.columns: print("errors:", df.err.notna().sum())
    cols = [c for c in df.columns if c not in ("id", "ya", "n_g", "glen", "official_well", "err", "n_dup50", "n_dup80", "n_dup95", "nkeep50", "nkeep80")]
    pw = df.groupby("id")[cols].mean()
    print("well-mean of window scores (the competition aggregate):")
    print(pw.mean().round(4).to_string())
    print("sanity: max |self - official| =", float((pw.self_score - df.groupby('id').official_well.first()).abs().max()))
    print("\nwindows per well: quantiles", df.groupby("id").size().quantile([0, .25, .5, .75, .95, 1]).tolist())
    print("n_g per window value counts (share):", (df.n_g.value_counts(normalize=True).sort_index().head(12).round(3)).to_dict())
    print("windows with >=1 duplicate (F>=0.5):", round(float((df.n_dup50 > 0).mean()), 4), " F>=0.8:", round(float((df.n_dup80 > 0).mean()), 4), " F>=0.95:", round(float((df.n_dup95 > 0).mean()), 4))
    print("share of GT curve-windows that have a duplicate (F>=0.5):", round(float(df.n_dup50.sum() / df.n_g.sum()), 4), " (F>=0.8):", round(float(df.n_dup80.sum() / df.n_g.sum()), 4))
    print("wells with any duplicate window:", round(float((df.groupby('id').n_dup50.max() > 0).mean()), 4))
