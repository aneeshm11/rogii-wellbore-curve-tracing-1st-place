"""Is an annotation that does not sit on ink a displaced copy of a curve that is on the scan?  For chunks of 1600 rows
of every annotated curve: ink agreement (share of curve points with ink within +-1 px) over a grid of shifts (dy, dx)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import imio, store, mt
DY = np.arange(-600, 601, 2); DX = np.arange(-80, 81, 2)

def chunk_scan(st, pts):
    y0 = int(pts[:, 1].min()); y1 = int(pts[:, 1].max()) + 1
    ya = max(0, y0 + DY[0] - 2); yb = min(st.H, y1 + DY[-1] + 3)
    xa = max(0, int(pts[:, 0].min()) + DX[0] - 3); xb = min(st.W, int(pts[:, 0].max()) + DX[-1] + 4)
    img = st.crop(ya, yb, xa, xb); mn = img[..., :3].min(-1).astype(np.int16); bg = np.median(mn)
    ink = mn < min(bg - 50, 170)
    ink = ink | np.roll(ink, 1, 1) | np.roll(ink, -1, 1)                    # +-1 px tolerance in x
    py = np.rint(pts[:, 1]).astype(int) - ya; px = np.rint(pts[:, 0]).astype(int) - xa
    best = (0.0, 0, 0); zero = 0.0
    H, Wd = ink.shape
    for dy in DY:
        yy = py + dy; ok = (yy >= 0) & (yy < H)
        if ok.sum() < 0.8 * len(py): continue
        row = ink[yy[ok]]                                                    # (n, Wd)
        xx = px[ok][:, None] + DX[None, :]; okx = (xx >= 0) & (xx < Wd)
        hit = np.take_along_axis(row, np.clip(xx, 0, Wd - 1), 1) & okx
        sc = hit.mean(0)
        j = int(np.argmax(sc))
        if sc[j] > best[0]: best = (float(sc[j]), int(dy), int(DX[j]))
        if dy == 0: zero = float(sc[len(DX) // 2])
    return zero, best

for wid in sys.argv[1:]:
    curves, zone = imio.load_ann(wid)
    with store.open_store(wid) as st:
        print(f"== {wid} H {st.H} W {st.W} | {len(curves)} annotated curves")
        for ci, parts in enumerate(curves[:3]):
            pts = np.concatenate([np.asarray(p, float) for p in parts])
            # 1-px resampling along y (row-wise x by interpolation is enough for this check)
            o = np.argsort(pts[:, 1], kind="stable"); y = pts[o, 1]; x = pts[o, 0]
            yy = np.arange(np.ceil(y[0]), np.floor(y[-1]) + 1); xx = np.interp(yy, y, x); P = np.column_stack([xx, yy])
            n = len(P); out = []
            for a in np.linspace(0, max(0, n - 1600), num=min(6, max(1, n // 1600))).astype(int):
                z, b = chunk_scan(st, P[a: a + 1600])
                out.append(f"y {int(P[a, 1])}: on-ink {z:.2f} -> best {b[0]:.2f} at dy {b[1]:+d} dx {b[2]:+d}")
            print(f"   curve {ci} rows {int(yy[0])}-{int(yy[-1])} x-std {xx.std():.0f}: " + " | ".join(out))
