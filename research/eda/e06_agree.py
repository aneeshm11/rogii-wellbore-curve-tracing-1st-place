"""EDA 06: does the annotation lie on ink? Per annotated curve: share of sampled curve points that fall on (dilated)
non-paper pixels. Low values = misregistered or wrong annotation (label noise for training, irreducible loss in
validation). Also tries small global shifts to see whether a constant offset explains the mismatch."""
import os, sys, json, time
import numpy as np, pandas as pd, cv2
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, store, geom

HWIN = 400
SHIFTS = [(0, 0)] + [(dx, dy) for dx in (-12, -6, 6, 12) for dy in (0,)] + [(0, dy) for dy in (-12, -6, 6, 12)]


def one(wid):
    try:
        ann = data.Ann(wid)
        st = store.open_store(wid)
        H, W = st.H, st.W
        za, zb = float(ann.zone[:, 1].min()), float(ann.zone[:, 3].max())
        rng = np.random.default_rng(abs(hash(wid)) % 2**32)
        n = int(min(16, max(2, (zb - za) // HWIN)))
        ys = np.unique(rng.uniform(max(0, za), max(za + 1, min(H, zb) - HWIN), n).astype(int))
        hits = {}; tot = {}; hs = {s: 0 for s in SHIFTS}; ts = 0
        for y0 in ys:
            y0 = int(max(0, min(y0, H - HWIN))) if H > HWIN else 0
            img = st.crop(y0, y0 + HWIN, 0, W)
            ink = (img.min(2) < 200).astype(np.uint8)
            ink = cv2.dilate(ink, np.ones((5, 5), np.uint8)) > 0                  # +-2 px
            lohi, zone, ids = ann.crop(y0, y0 + HWIN, 0, W, min_rows=4)
            for k in range(len(lohi)):
                lo, hi = lohi[k, :, 0], lohi[k, :, 1]
                rr = np.flatnonzero(hi >= lo)
                if len(rr) == 0: continue
                xs = np.concatenate([lo[rr], hi[rr], (lo[rr] + hi[rr]) / 2]); yy = np.concatenate([rr, rr, rr])
                for (dx, dy) in SHIFTS:
                    xi = np.rint(xs + dx).astype(int); yi = yy + dy
                    ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < HWIN)
                    h = int(ink[yi[ok], xi[ok]].sum())
                    hs[(dx, dy)] += h
                    if (dx, dy) == (0, 0):
                        inb = int(ok.sum())
                        hits[int(ids[k])] = hits.get(int(ids[k]), 0) + h; tot[int(ids[k])] = tot.get(int(ids[k]), 0) + len(xs)
                ts += len(xs)
        st.close()
        best = max(hs, key=lambda s: hs[s])
        return dict(id=wid, n_pts=ts, agree=hs[(0, 0)] / max(1, ts), best_shift=json.dumps(best), best_agree=hs[best] / max(1, ts),
                    curves=json.dumps({k: [hits[k], tot[k]] for k in tot}))
    except Exception as e:
        return dict(id=wid, err=repr(e)[:200])


if __name__ == "__main__":
    w = data.wells_table()
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, w.id.tolist(), chunksize=8)
    d = pd.DataFrame(res).merge(w[["id", "part", "mode", "W", "H", "n_curves"]], on="id")
    d.to_parquet("/workspace/rogii/work/eda/out/e06_agree.parquet")
    if "err" in d.columns: print("errors:", int(d.err.notna().sum()))
    print(f"{len(d)} wells {time.time() - t0:.0f}s")
    print("well-level agreement quantiles:", d.agree.quantile([.01, .02, .05, .1, .25, .5, .75]).round(3).tolist())
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        print(f"   wells with agreement < {thr}: {int((d.agree < thr).sum())} ({float((d.agree < thr).mean()):.3f})")
    print("by mode (median, share < 0.5):"); print(d.groupby("mode").agree.agg(["median", lambda s: (s < 0.5).mean(), "size"]).round(3).to_string())
    bad = d[d.agree < 0.5]
    print("among wells < 0.5: share where a +-6/12 px shift lifts agreement above 0.7:", round(float((bad.best_agree > 0.7).mean()), 3))
    print(bad.sort_values("agree").head(15)[["id", "part", "mode", "W", "n_curves", "agree", "best_shift", "best_agree"]].to_string())
    # per-curve
    rows = []
    for r in d.itertuples():
        if isinstance(r.curves, str):
            for k, (h, t) in json.loads(r.curves).items():
                if t >= 300: rows.append((r.id, int(k), h / t, t, r.mode, r.part))
    c = pd.DataFrame(rows, columns=["id", "k", "agree", "n", "mode", "part"])
    c.to_parquet("/workspace/rogii/work/eda/out/e06_agree_curves.parquet")
    print(f"\ncurves: {len(c)} | agreement quantiles", c.agree.quantile([.01, .02, .05, .1, .25, .5]).round(3).tolist())
    for thr in (0.3, 0.5, 0.7):
        print(f"   curves with agreement < {thr}: {float((c.agree < thr).mean()):.4f}")
    print("by mode:", c.groupby("mode").agree.median().round(3).to_dict())
