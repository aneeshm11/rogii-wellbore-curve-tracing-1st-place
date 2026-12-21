"""EDA 07: is the annotation in the image's frame?  For every well: share of annotated curve points that fall on ink
under four rigid frames - identity, mirrored in x, mirrored in y, rotated by 180 degrees.
A well whose annotation fits a flipped / rotated frame clearly better than its own was annotated on a flipped / rotated
view of the scan: the model traces the right curves and they are scored at the wrong place."""
import os, sys, json, time
import numpy as np, pandas as pd, cv2
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, store

HWIN = 400
NAMES = ("id", "hflip", "vflip", "rot180")


def one(wid):
    try:
        ann = data.Ann(wid)
        st = store.open_store(wid)
        H, W = st.H, st.W
        za, zb = float(ann.zone[:, 1].min()), float(ann.zone[:, 3].max())
        rng = np.random.default_rng(abs(hash(wid)) % 2**32)
        n = int(min(12, max(2, (zb - za) // HWIN)))
        ys = np.unique(rng.uniform(max(0, za), max(za + 1, min(H, zb) - HWIN), n).astype(int))
        hs = np.zeros(4); ts = 0
        for y0 in ys:
            y0 = int(max(0, min(y0, H - HWIN))) if H > HWIN else 0
            h_ = min(HWIN, H - y0)
            lohi, zone, ids = ann.crop(y0, y0 + h_, 0, W, min_rows=4)
            if len(lohi) == 0:
                continue
            xs = []; yy = []
            for k in range(len(lohi)):
                lo, hi = lohi[k, :, 0], lohi[k, :, 1]
                rr = np.flatnonzero(hi >= lo)
                if len(rr) == 0: continue
                xs.append((lo[rr] + hi[rr]) / 2); yy.append(rr)
            if not xs: continue
            xs = np.rint(np.concatenate(xs)).astype(int); yy = np.concatenate(yy)
            ok = (xs >= 0) & (xs < W) & (yy >= 0) & (yy < h_)
            xs = xs[ok]; yy = yy[ok]
            def inkmap(a, b):
                img = st.crop(a, b, 0, W)
                ink = (img.min(2) < 200).astype(np.uint8)
                return cv2.dilate(ink, np.ones((5, 5), np.uint8)) > 0
            A = inkmap(y0, y0 + h_)
            yb0 = H - (y0 + h_)                                   # rows of the image that the y-mirrored window reads
            B = inkmap(yb0, yb0 + h_)[::-1]                        # B[r] = image row H-1-(y0+r)
            hs[0] += A[yy, xs].sum(); hs[1] += A[yy, W - 1 - xs].sum(); hs[2] += B[yy, xs].sum(); hs[3] += B[yy, W - 1 - xs].sum()
            ts += len(xs)
        st.close()
        r = dict(id=wid, n_pts=ts)
        for j, nme in enumerate(NAMES):
            r["a_" + nme] = hs[j] / max(1, ts)
        return r
    except Exception as e:
        return dict(id=wid, err=repr(e)[:200])


if __name__ == "__main__":
    w = data.wells_table()
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, w.id.tolist(), chunksize=8)
    d = pd.DataFrame(res).merge(w[["id", "part", "mode", "W", "H", "n_curves"]], on="id")
    d.to_parquet("/workspace/rogii/work/eda/out/e07_frames.parquet")
    if "err" in d.columns: print("errors:", int(d.err.notna().sum()), d[d.err.notna()].err.iloc[0] if d.err.notna().any() else "")
    d = d[d.n_pts > 0]
    cols = ["a_" + n_ for n_ in NAMES]
    d["best"] = d[cols].values.argmax(1); d["best_name"] = [NAMES[i] for i in d.best]
    d["other"] = d[cols[1:]].max(1); d["gain"] = d.other - d.a_id
    print(f"{len(d)} wells, {time.time() - t0:.0f}s")
    print("best frame by well:", d.best_name.value_counts().to_dict())
    for thr in (0.1, 0.2, 0.3):
        m = d.gain > thr
        print(f"  another frame fits better by > {thr}: {int(m.sum())} wells ({m.mean():.4f}) | by frame {d[m].best_name.value_counts().to_dict()} | by mode {d[m]['mode'].value_counts().to_dict()} | by part b12: {int((m & (d.part == 'b12')).sum())}")
    bad = d[d.gain > 0.1].sort_values("gain", ascending=False)
    print(bad[["id", "part", "mode", "W", "H", "n_curves", "a_id", "a_hflip", "a_vflip", "a_rot180", "best_name"]].round(3).head(60).to_string())
    low = d[(d.a_id < 0.6)]
    print(f"wells with identity agreement < 0.6: {len(low)}; of them another frame > 0.85: {int((low.other > 0.85).sum())}")
