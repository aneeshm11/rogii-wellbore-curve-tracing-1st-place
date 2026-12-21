"""Visual checks: raw scan next to the scan with annotated curves (one colour per curve) and zone rectangles."""
import os, sys, json
import numpy as np, cv2
sys.path.insert(0, "/workspace/rogii/work")
from lib import imio

PAL = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (0, 180, 180), (240, 50, 230),
       (128, 128, 0), (170, 110, 40), (0, 0, 128), (128, 0, 0), (0, 128, 128), (255, 0, 0), (0, 200, 0), (0, 0, 255)]


def overlay(img, curves, zone, y0, thick=2, pred=None, x0=0):
    """img: rows [y0, y0+h) of the scan, columns [x0, x0+w). Returns the annotated copy."""
    o = img.copy()
    h, w = o.shape[:2]
    if zone is not None:
        for (zx0, zy0, zx1, zy1) in zone:
            if zy1 < y0 or zy0 > y0 + h: continue
            cv2.rectangle(o, (int(zx0) - x0, int(max(zy0, y0 - 5) - y0)), (int(zx1) - x0, int(min(zy1, y0 + h + 5) - y0)), (255, 215, 0), 2)
    for k, parts in enumerate(curves):
        col = PAL[k % len(PAL)]
        for a in parts:
            if a[-1, 1] < y0 - 50 or a[0, 1] > y0 + h + 50: continue
            m = (a[:, 1] >= y0 - 200) & (a[:, 1] <= y0 + h + 200)
            i = np.flatnonzero(m)
            if len(i) == 0: continue
            lo, hi = max(0, i[0] - 1), min(len(a), i[-1] + 2)
            p = a[lo:hi].astype(np.int64).copy(); p[:, 1] -= y0; p[:, 0] -= x0
            p = np.clip(p, -30000, 30000).astype(np.int32)
            cv2.polylines(o, [p.reshape(-1, 1, 2)], False, col, thick, cv2.LINE_AA)
    return o


def panel(wid, y0, y1, part=None, x0=0, x1=None, scale=1.0, thick=2, sep=6):
    path = imio.image_path(wid, part)
    with imio.Scan(path) as s:
        img = s.rows(y0, y1)
        H, W = s.H, s.W
    x1 = W if x1 is None else min(W, x1)
    img = img[:, x0:x1]
    try:
        curves, zone = imio.load_ann(wid)
    except FileNotFoundError:
        curves, zone = [], None
    ov = overlay(img, curves, zone, y0, thick, x0=x0)
    out = np.concatenate([img, np.full((img.shape[0], sep, 3), 0, np.uint8), ov], axis=1)
    if scale != 1.0:
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return out, (H, W, len(curves))


if __name__ == "__main__":
    # usage: viz.py out.png wid y0 y1 [x0 x1 scale]
    out, wid, y0, y1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    x0 = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    x1 = int(sys.argv[6]) if len(sys.argv) > 6 else None
    sc = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
    im, info = panel(wid, y0, y1, x0=x0, x1=x1, scale=sc)
    cv2.imwrite(out, im[:, :, ::-1])
    print(out, im.shape, info)
