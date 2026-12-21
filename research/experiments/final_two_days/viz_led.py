"""scan | our kept curves (green = matched, red = spurious) | annotation (blue = matched, orange = missed):  viz_led.py <out> <wid:ya:y0:rows> ..."""
import sys; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); O = sys.argv[1]; A_ = sys.argv[2:]; sys.argv = ["rowdiag.py", "/workspace/scratch/fx/rd_unused"]
import numpy as np, pandas as pd, cv2
import rowdiag as D
from lib import store
V, L, M = D.V, D.L, D.M; sol = L.sol_b12().set_index("id"); P = pd.read_parquet("/workspace/scratch/fx/rd/pairs.parquet"); out = []
for a in A_:
    wid, ya, y0, n = a.split(":")[0], *map(int, a.split(":")[1:]); g = P[(P.id == wid) & (P.ya == ya)]; okk, okg = set(g.k), set(g.gi); w = next(x for x in L.windows_of(wid, V.KM[wid]) if int(x["ya"]) == ya); st = store.open_store(wid); im = st.rows(ya + y0, min(st.shape[0], ya + y0 + n))[:, :, ::-1].copy(); st.close(); n = im.shape[0]; b = (255 - (255 - im.astype(int)) // 3).astype(np.uint8); c = b.copy()
    zone = np.asarray(M._parse_zone(sol.zone[wid]), float); zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = M._Parts(M._parse_curves(sol.curves[wid], ValueError, "gt")).window(zc)
    for q in L.wc_ident(w, max_jump=256.0, max_gap=8):
        for p in q["parts"]: cv2.polylines(b, [np.rint(np.asarray(p) - [0, ya + y0]).astype(np.int32).reshape(-1, 1, 2)], False, (0, 150, 0) if q["k"] in okk else (0, 0, 255), 2, cv2.LINE_AA)
    for j, q in enumerate(G):
        for x_, y_ in q.pts[::2]:
            if y0 <= y_ - ya < y0 + n: cv2.circle(c, (int(x_), int(y_ - ya - y0)), 1, (220, 60, 0) if j in okg else (0, 140, 255), -1)
    cv2.putText(b, f"{wid} {ya}: {len(okk)} matched, red = spurious", (6, 18), 0, 0.5, (0, 0, 0), 1); cv2.putText(c, f"annotation: {len(G)} curves, orange = missed", (6, 18), 0, 0.5, (0, 0, 0), 1); s = (n, 6, 3); v = np.concatenate([im, np.zeros(s, np.uint8), b, np.zeros(s, np.uint8), c], 1); f = 1900 / v.shape[1]; out.append(cv2.resize(v, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR))
cv2.imwrite(O, np.concatenate(out, 0)); print(O)
