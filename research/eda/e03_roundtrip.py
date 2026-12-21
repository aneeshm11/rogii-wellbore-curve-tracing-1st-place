"""EDA 03: how much score survives the per-row interval representation (the form a mask-based model outputs)?

GT curves -> (lo, hi) per row -> polyline -> official metric against the GT, for several degradations:
  rt1        stride 1, exact intervals
  thick_erode  intervals of a 3-px-thick mask (x +-1.5, y dilated by 1), thinned back by interval erosion
  rt2        stride 2 (rows pooled in pairs, x snapped to the stride-2 grid)
  rt4        stride 4
  rt1_win    rt1 cut at the 1600-row window borders and packed as independent pieces (cross-window identity dropped)
  bridge     rt1 with null gaps bridged (parts of a curve joined by straight lines)
  rt1_g2     rt1 where gaps of <= 2 rows are bridged
Scored with the organisers' compiled kernel through metric.score_per_well (n_jobs capped).
"""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import mt, imio, geom, guard

OUT = "/workspace/rogii/work/eda/out"
PART = os.environ.get("PART", "b12")


def rows_all(curves):
    out = []
    for c in curves:
        if not c: continue
        y0 = int(np.floor(min(a[0, 1] for a in c))) - 2; y1 = int(np.ceil(max(a[-1, 1] for a in c))) + 3
        lo, hi = geom.curve_rows(c, y0, y1)
        out.append((y0, lo, hi))
    return out


def poly(y0, lo, hi, **kw):
    return [geom.simplify(p, 0.75) for p in geom.rows_to_polyline(lo, hi, y0, **kw)]


def pool(lo, hi, y0, s):
    """Emulates a stride-s mask: rows pooled in groups of s (aligned to the image grid), x snapped to cells of s."""
    a = y0 % s
    if a:                                  # pad at the top so that groups align with multiples of s
        lo = np.r_[np.full(a, geom.INF, np.float32), lo]; hi = np.r_[np.full(a, -geom.INF, np.float32), hi]; y0 -= a
    n = (len(lo) + s - 1) // s * s
    lo = np.r_[lo, np.full(n - len(lo), geom.INF, np.float32)].reshape(-1, s).min(1)
    hi = np.r_[hi, np.full(n - len(hi), -geom.INF, np.float32)].reshape(-1, s).max(1)
    ok = hi >= lo
    lo2 = np.where(ok, np.floor(lo / s), geom.INF); hi2 = np.where(ok, np.floor(hi / s), -geom.INF)
    parts = geom.rows_to_polyline(lo2.astype(np.float32), hi2.astype(np.float32), 0, wide=1.0)
    return [geom.simplify(np.column_stack([p[:, 0] * s + (s - 1) / 2, p[:, 1] * s + y0 + (s - 1) / 2]), 0.75) for p in parts]


def thick(lo, hi):
    ok = hi >= lo
    l = np.where(ok, lo - 1.5, geom.INF); h = np.where(ok, hi + 1.5, -geom.INF)
    lp = np.r_[geom.INF, l, geom.INF]; hp = np.r_[-geom.INF, h, -geom.INF]
    l2 = np.minimum(np.minimum(lp[:-2], lp[1:-1]), lp[2:]); h2 = np.maximum(np.maximum(hp[:-2], hp[1:-1]), hp[2:])
    return l2.astype(np.float32), h2.astype(np.float32)


def erode(lo, hi, hw=1.5):
    """Undo the mask thickening: intersect the intervals of rows y-1..y+1, shrink by hw (fallback: the row's centre)."""
    ok = hi >= lo
    lp = np.r_[lo[:1], lo, lo[-1:]]; hp = np.r_[hi[:1], hi, hi[-1:]]
    l = np.maximum(np.maximum(lp[:-2], lp[1:-1]), lp[2:]) + hw
    h = np.minimum(np.minimum(hp[:-2], hp[1:-1]), hp[2:]) - hw
    bad = ok & (h < l)
    c = (lo + hi) / 2
    l = np.where(bad, c, l); h = np.where(bad, c, h)
    return np.where(ok, l, geom.INF).astype(np.float32), np.where(ok, h, -geom.INF).astype(np.float32)


def windowed(rows, chunk=1600):
    """Cut every curve at the window borders; piece j of a window goes to submission curve j."""
    slots = {}
    for y0, lo, hi in rows:
        y1 = y0 + len(lo)
        for wa in range((y0 // chunk) * chunk, y1, chunk):
            a, b = max(y0, wa), min(y1, wa + chunk)
            if b - a < 2: continue
            parts = poly(a, lo[a - y0:b - y0], hi[a - y0:b - y0])
            if parts: slots.setdefault(wa, []).append(parts)
    n = max((len(v) for v in slots.values()), default=0)
    out = [[] for _ in range(n)]
    for wa, lst in slots.items():
        for j, parts in enumerate(lst):
            out[j].extend(parts)
    return [c for c in out if c]


def one(wid):
    curves, zone = imio.load_ann(wid)
    rows = rows_all(curves)
    v = {}
    v["rt1"] = [poly(y0, lo, hi) for y0, lo, hi in rows]
    v["thick_erode"] = [poly(y0, *erode(*thick(lo, hi))) for y0, lo, hi in rows]
    v["rt2"] = [pool(lo, hi, y0, 2) for y0, lo, hi in rows]
    v["rt4"] = [pool(lo, hi, y0, 4) for y0, lo, hi in rows]
    v["rt1_win"] = windowed(rows)
    v["bridge"] = [[np.concatenate(p)] if len(p) else [] for p in v["rt1"]]
    v["rt1_g2"] = [poly(y0, lo, hi, max_gap=2) for y0, lo, hi in rows]
    npts = {k: int(sum(len(a) for c in cs for a in c)) for k, cs in v.items()}
    return wid, {k: mt.curves_to_json(cs) for k, cs in v.items()}, npts, max(len(cs) for cs in v.values())


if __name__ == "__main__":
    w = pd.read_parquet("/workspace/rogii/work/ann/wells.parquet")
    ids = w[w.part == PART].id.tolist()
    sol = pd.read_csv(f"/workspace/rogii/data/train_curves_{PART}.csv", dtype={"id": str})
    t0 = time.time()
    with get_context("fork").Pool(6) as pool_:
        res = pool_.map(one, ids, chunksize=4)
    print("built", f"{time.time() - t0:.0f}s", "max curves in a well:", max(r[3] for r in res), flush=True)
    names = list(res[0][1].keys())
    table = {}
    for k in names:
        sub = pd.DataFrame({"id": [r[0] for r in res], "curves": [r[1][k] for r in res]})
        mean, pw = mt.score_frames(sol, sub, n_jobs=6)
        table[k] = pw
        print(f"{k:10s} score {mean:.5f}   mean pts/well {np.mean([r[2][k] for r in res]):.0f}   {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(table).to_parquet(f"{OUT}/e03_roundtrip_{PART}.parquet")
    df = pd.DataFrame(table)
    print("\nworst wells for rt1:"); print(df.sort_values("rt1").head(12).round(4).to_string())
