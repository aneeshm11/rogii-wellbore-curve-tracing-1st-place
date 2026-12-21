"""Zoomed crop of a scan with the annotation polyline and its vertices. usage: zoom.py out.png wid y0 y1 x0 x1 [zoom]"""
import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, cv2
from lib import imio
out, wid, y0, y1, x0, x1 = sys.argv[1], sys.argv[2], *[int(v) for v in sys.argv[3:7]]
z = int(sys.argv[7]) if len(sys.argv) > 7 else 4
with imio.Scan(imio.image_path(wid)) as s:
    img = s.rows(y0, y1)[:, x0:x1]
curves, zone = imio.load_ann(wid)
big = cv2.resize(img, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST)
ov = big.copy()
PAL = [(230, 25, 75), (0, 130, 200), (60, 180, 75), (245, 130, 48), (145, 30, 180), (0, 180, 180)]
nv = 0
for k, parts in enumerate(curves):
    col = PAL[k % len(PAL)]
    for a in parts:
        m = (a[:, 1] >= y0 - 30) & (a[:, 1] <= y1 + 30)
        i = np.flatnonzero(m)
        if len(i) == 0:
            continue
        p = a[max(0, i[0] - 1): i[-1] + 2].astype(float)
        q = np.stack([(p[:, 0] - x0 + 0.5) * z, (p[:, 1] - y0 + 0.5) * z], 1)
        cv2.polylines(ov, [q.round().astype(np.int32).reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)
        for (qx, qy) in q:
            if 0 <= qx < ov.shape[1] and 0 <= qy < ov.shape[0]:
                cv2.circle(ov, (int(round(qx)), int(round(qy))), 2, col, -1); nv += 1
res = np.concatenate([big, np.zeros((big.shape[0], 6, 3), np.uint8), ov], 1)
cv2.imwrite(out, res[:, :, ::-1]); print(out, res.shape, "vertices drawn", nv)
