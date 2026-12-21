"""crops of the scans:  head.py <out> <wid:y0:rows:x0:x1[:scale]> ..."""
import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, cv2
from lib import store
O = sys.argv[1]; out = []
for a in sys.argv[2:]:
    p = a.split(":"); wid, y0, n, x0, x1 = p[0], *map(int, p[1:5]); sc = float(p[5]) if len(p) > 5 else 1.0
    st = store.open_store(wid); H, W, C = st.shape; im = st.rows(y0, min(H, y0 + n)); st.close(); im = np.repeat(im, 3, 2) if im.shape[2] == 1 else im[:, :, :3]; im = im[:, max(0, x0):min(W, x1), ::-1].copy()
    if sc != 1: im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
    cv2.putText(im, f"{wid} H {H} W {W} y {y0}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 220), 1, cv2.LINE_AA); out.append(im)
h = max(i.shape[0] for i in out); out = [cv2.copyMakeBorder(i, 0, h - i.shape[0], 0, 10, cv2.BORDER_CONSTANT, value=(0, 0, 0)) for i in out]; im = np.concatenate(out, 1); cv2.imwrite(O, im); print(O, im.shape)
