"""share of annotated points that lie on ink, for every labelled well (10 stripes of 1,024 rows), on steep pieces only + the same share for the annotation moved by 37 rows (chance level)"""
import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
from lib import store, data, imio
def one(a):
    w, H, W, part = a
    try:
        cv, z = imio.load_ann(w); z = np.asarray(z, float); st = store.open_store(w); P = []
        for c in cv:
            for p in c:
                p = np.asarray(p, float)
                if len(p) < 2: continue
                yy = np.arange(np.ceil(p[:, 1].min()), p[:, 1].max()); o = np.argsort(p[:, 1], kind="stable"); P.append(np.stack([np.interp(yy, p[o, 1], p[o, 0]), yy], 1))
        if not P: st.close(); return w, part, W, H, np.nan, np.nan, 0, 0., 0., 0., 0.
        P = np.concatenate(P); ya, yb = P[:, 1].min(), P[:, 1].max(); h = h2 = n = 0
        for f in np.linspace(.03, .97, 10):
            y0 = int(np.clip(ya + f * (yb - ya) - 512, 0, max(0, H - 1100))); im = st.rows(y0, min(H, y0 + 1100)); g = im.min(2); k = g < np.minimum(190, np.median(g, axis=1, keepdims=True) - 25) if np.median(g) > 60 else g > 120; d = k.copy()
            for s in (1, 2, 3): d |= np.roll(k, s, 1) | np.roll(k, -s, 1)
            q = P[(P[:, 1] >= y0) & (P[:, 1] < y0 + min(1024, im.shape[0] - 40))]
            if len(q) == 0: continue
            q = q[:: max(1, len(q) // 1500)]; y = (q[:, 1] - y0).astype(int); x = np.clip(np.rint(q[:, 0]).astype(int), 0, W - 1); h += d[y, x].sum(); h2 += d[np.minimum(y + 37, im.shape[0] - 1), x].sum(); n += len(q)
        st.close(); return w, part, W, H, h / max(1, n), h2 / max(1, n), n, ya, yb, z[:, 1].min(), z[:, 3].max()
    except Exception as e: return w, part, W, H, np.nan, np.nan, -1, 0., 0., 0., 0.
if __name__ == "__main__":
    t = data.wells_table(); parts = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] != "all" else None; t = t if parts is None else t[t.part.isin(parts)]
    with get_context("fork").Pool(9) as pool: r = pool.map(one, [(x.id, int(x.H), int(x.W), x.part) for x in t.itertuples()], chunksize=8)
    d = pd.DataFrame(r, columns=["id", "part", "W", "H", "ink", "ink37", "n", "y0", "y1", "z0", "z1"]); d.to_parquet("/workspace/scratch/fx/inkall.parquet"); print(len(d), "wells | errors", int((d.n < 0).sum())); print(d.ink.describe(percentiles=[.005, .01, .02, .05, .1, .5]).round(3).to_dict())
