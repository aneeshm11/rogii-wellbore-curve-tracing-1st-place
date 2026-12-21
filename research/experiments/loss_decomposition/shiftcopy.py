"""Are there annotated stretches that are a SIDEWAYS-SHIFTED COPY of a traced curve (annotation at the unwrapped position of a
wrapped curve)?  For every held-out well / window / annotated curve: rows where no candidate lies within 4 px; for those rows,
look for a candidate whose path is parallel to the annotation at a constant offset |d| >= 30 px over a run of >= 60 rows."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data, imio, infer, mt
PRED = "/workspace/rogii/work/runs/merged/s06m2_c03_c04/val"
T = pd.read_parquet(f"{PRED}/cands_s2.parquet", columns=["id", "ya", "k", "s2"]); GS = {i: g for i, g in T.groupby("id")}

def gt_rows(curves, y0, y1):
    """per annotated curve: arrays (lo, hi) over rows y0..y1-1 (nan where absent); a curve is a function x(y) up to sweeps."""
    out = []
    for parts in curves:
        lo = np.full(y1 - y0, np.nan); hi = np.full(y1 - y0, np.nan)
        for p in parts:
            p = np.asarray(p, float)
            if len(p) < 2 or p[-1, 1] < y0 or p[0, 1] >= y1: continue
            for (xa, ya_), (xb, yb) in zip(p[:-1], p[1:]):
                if yb < y0 or ya_ >= y1: continue
                r0 = int(max(y0, np.ceil(ya_))); r1 = int(min(y1 - 1, np.floor(yb)))
                if yb == ya_:
                    r = int(round(ya_)) - y0
                    if 0 <= r < y1 - y0: lo[r] = np.nanmin([lo[r], min(xa, xb)]); hi[r] = np.nanmax([hi[r], max(xa, xb)])
                    continue
                for y in range(r0, r1 + 1):
                    x = xa + (xb - xa) * (y - ya_) / (yb - ya_); r = y - y0
                    lo[r] = x if np.isnan(lo[r]) else min(lo[r], x); hi[r] = x if np.isnan(hi[r]) else max(hi[r], x)
        out.append((lo, hi))
    return out

def one(wid):
    try: curves, zone = imio.load_ann(wid)
    except Exception: return []
    km = {(int(r.ya), int(r.k)): float(r.s2) for r in GS[wid].itertuples()} if wid in GS else {}
    rows = []
    for w in infer.load_dump(f"{PRED}/{wid}.npz"):
        ya = int(w["ya"]); n = len(w["prob"])
        if n == 0: continue
        G = gt_rows(curves, ya, ya + 1600)
        clo = np.repeat(w["lo"].astype(np.float32), 2, axis=1)[:, :1600] * 1.0; chi = np.repeat(w["hi"].astype(np.float32), 2, axis=1)[:, :1600] * 1.0
        if clo.shape[1] < 1600:
            pad = 1600 - clo.shape[1]; clo = np.pad(clo, ((0, 0), (0, pad)), constant_values=-1); chi = np.pad(chi, ((0, 0), (0, pad)), constant_values=-1)
        pres = clo >= 0; clo = np.where(pres, clo * 2.0, np.nan); chi = np.where(pres, chi * 2.0 + 1.0, np.nan); cmid = (clo + chi) / 2; cw = chi - clo
        for gi, (lo, hi) in enumerate(G):
            m = ~np.isnan(lo)
            if m.sum() < 60: continue
            # rows of this annotated curve not reached by ANY candidate within 4 px
            d_lo = clo - hi[None, :]; d_hi = lo[None, :] - chi; gap = np.maximum(np.maximum(d_lo, d_hi), 0.0)
            reach = np.where(pres, gap, np.inf).min(0) <= 4.0
            unc = m & ~reach
            if unc.sum() < 60: continue
            gmid = (lo + hi) / 2; gw = hi - lo; best = None
            for c in range(n):
                ok = unc & pres[c] & (gw <= 12) & (cw[c] <= 12)
                if ok.sum() < 60: continue
                d = gmid - cmid[c]; dv = d[ok]; med = float(np.median(dv))
                if abs(med) < 30: continue
                par = ok & (np.abs(d - med) <= 5.0)
                # longest run of parallel rows (allowing short holes)
                idx = np.flatnonzero(par)
                if len(idx) < 60: continue
                brk = np.flatnonzero(np.diff(idx) > 12); st = np.r_[0, brk + 1]; en = np.r_[brk, len(idx) - 1]; L = (en - st + 1).max()
                tot = int(par.sum())
                if L >= 60 and (best is None or tot > best[1]): best = (c, tot, med, int(L), float(w["prob"][c]), km.get((ya, c), np.nan))
            if best:
                rows.append(dict(id=wid, ya=ya, g=gi, glen=int(m.sum()), unc=int(unc.sum()), cand=best[0], par=best[1], dx=best[2], run=best[3], prob=best[4], s2=best[5]))
            else:
                rows.append(dict(id=wid, ya=ya, g=gi, glen=int(m.sum()), unc=int(unc.sum()), cand=-1, par=0, dx=np.nan, run=0, prob=np.nan, s2=np.nan))
    return rows

if __name__ == "__main__":
    t0 = time.time(); ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr]); d.to_parquet("/workspace/scratch/lift/shiftcopy.parquet")
    W = data.wells_table().set_index("id"); d["mode"] = W.loc[d.id, "mode"].values
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(f"annotated curve-windows with >= 60 rows that no candidate reaches: {len(d)} in {d.id.nunique()} wells | {time.time() - t0:.0f}s")
    s = d[d.cand >= 0]
    print(f"of these, a candidate runs PARALLEL at a constant sideways offset (|dx| >= 30 px, run >= 60 rows): {len(s)} curve-windows in {s.id.nunique()} wells | rows: unreached {int(d.unc.sum())}, explained by a shifted copy {int(s.par.sum())} ({s.par.sum() / d.unc.sum():.1%})")
    print("offset |dx| quantiles:", s.dx.abs().quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(0).tolist(), "| sign: right", int((s.dx > 0).sum()), "left", int((s.dx < 0).sum()))
    g = s.groupby("id").agg(windows=("ya", "nunique"), curves=("g", "nunique"), rows=("par", "sum"), dx_med=("dx", "median"), dx_min=("dx", "min"), dx_max=("dx", "max"), mode=("mode", "first")).sort_values("rows", ascending=False)
    print(g.head(40).round(0).to_string())
