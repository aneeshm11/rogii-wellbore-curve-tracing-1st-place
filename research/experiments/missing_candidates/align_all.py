"""Displacement of the annotation relative to the ink, per well: 6 chunks of 1600 rows along the two most informative
curves; best (dy, dx) in +-600 x +-80 px.  Output: one row per (well, curve, chunk)."""
import sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/nocand")
from lib import imio, store
DY = np.arange(-600, 601, 2); DX = np.arange(-80, 81, 2)

def chunk_scan(st, pts):
    y0 = int(pts[:, 1].min()); y1 = int(pts[:, 1].max()) + 1
    ya = max(0, y0 + DY[0] - 2); yb = min(st.H, y1 + DY[-1] + 3)
    xa = max(0, int(pts[:, 0].min()) + DX[0] - 3); xb = min(st.W, int(pts[:, 0].max()) + DX[-1] + 4)
    if yb - ya < 50 or xb - xa < 10: return None
    img = st.crop(ya, yb, xa, xb); mn = img[..., :3].min(-1).astype(np.int16); bg = np.median(mn)
    ink = mn < min(bg - 50, 170)
    ink = ink | np.roll(ink, 1, 1) | np.roll(ink, -1, 1)
    py = np.rint(pts[:, 1]).astype(int) - ya; px = np.rint(pts[:, 0]).astype(int) - xa
    H, Wd = ink.shape; best = (0.0, 0, 0); zero = np.nan; second = 0.0
    S = np.zeros((len(DY), len(DX)), np.float32)
    for i, dy in enumerate(DY):
        yy = py + dy; ok = (yy >= 0) & (yy < H)
        if ok.sum() < 0.8 * len(py): continue
        row = ink[yy[ok]]; xx = px[ok][:, None] + DX[None, :]; okx = (xx >= 0) & (xx < Wd)
        S[i] = (np.take_along_axis(row, np.clip(xx, 0, Wd - 1), 1) & okx).mean(0)
    i, j = np.unravel_index(int(np.argmax(S)), S.shape)
    zero = float(S[len(DY) // 2, len(DX) // 2])
    T = S.copy(); T[max(0, i - 6): i + 7, max(0, j - 6): j + 7] = 0                  # runner-up away from the peak
    return zero, float(S[i, j]), int(DY[i]), int(DX[j]), float(T.max())

def one(wid):
    try:
        curves, zone = imio.load_ann(wid); rows = []
        cs = []
        for ci, parts in enumerate(curves):
            pts = np.concatenate([np.asarray(p, float) for p in parts]) if len(parts) else np.zeros((0, 2))
            if len(pts) < 4: continue
            o = np.argsort(pts[:, 1], kind="stable"); y = pts[o, 1]; x = pts[o, 0]
            if y[-1] - y[0] < 300: continue
            yy = np.arange(np.ceil(y[0]), np.floor(y[-1]) + 1); xx = np.interp(yy, y, x)
            cs.append((float(np.abs(np.diff(xx)).mean()), ci, np.column_stack([xx, yy])))
        cs.sort(reverse=True)                                                        # the most wiggly curves localise best
        with store.open_store(wid) as st:
            for wig, ci, P in cs[:2]:
                n = len(P)
                for a in np.linspace(0, max(0, n - 1600), num=min(6, max(1, n // 800))).astype(int):
                    r = chunk_scan(st, P[a: a + 1600])
                    if r is None: continue
                    rows.append(dict(id=wid, ci=ci, y=int(P[a, 1]), zero=r[0], best=r[1], dy=r[2], dx=r[3], second=r[4], wig=wig, H=st.H, W=st.W))
        return rows
    except Exception as e:
        return [dict(id=wid, ci=-1, y=-1, zero=np.nan, best=np.nan, dy=0, dx=0, second=np.nan, wig=0.0, H=0, W=0)]

if __name__ == "__main__":
    t0 = time.time(); ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    with get_context("fork").Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 8) as pool:
        res = pool.map(one, ids, chunksize=1)
    d = pd.DataFrame([x for r in res for x in r]); d.to_parquet(sys.argv[2])
    print(len(ids), "wells,", len(d), "chunks,", f"{time.time() - t0:.0f}s")
