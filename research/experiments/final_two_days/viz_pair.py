"""held-out windows with poorly matched pairs: scan | our path (green where on the paired annotation, red where not) | annotation (blue).  viz_pair.py <out> <wid:ya:y0:rows> ..."""
import sys; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); O = sys.argv[1]; A_ = sys.argv[2:]; sys.argv = ["x"]
import numpy as np, pandas as pd, cv2
import variants_g1 as V
from lib import store
L = V.L; M = L.official(); sol = L.sol_b12().set_index("id"); P = pd.read_parquet("/workspace/scratch/fx/rd/pairs.parquet"); out = []
for a in A_:
    wid, ya, y0, n = a.split(":")[0], *map(int, a.split(":")[1:]); g = P[(P.id == wid) & (P.ya == ya)].sort_values("P"); w = next(x for x in L.windows_of(wid, V.KM[wid]) if int(x["ya"]) == ya); st = store.open_store(wid); im = st.rows(ya + y0, min(st.shape[0], ya + y0 + n))[:, :, ::-1].copy(); st.close(); n = im.shape[0]; b = im.copy(); c = im.copy()
    zone = np.asarray(M._parse_zone(sol.zone[wid]), float); zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = M._Parts(M._parse_curves(sol.curves[wid], ValueError, "gt")).window(zc)
    for j, q in enumerate(g.head(3).itertuples()):
        lo, hi = w["lo"][q.k].astype(float), w["hi"][q.k].astype(float); r = np.flatnonzero(lo >= 0); x = lo[r] + hi[r] + 0.5; y = ya + 0.9 + 2 * r; ok = np.isfinite(G[q.gi].tree.query(np.column_stack([x, y]), distance_upper_bound=4.0)[0])
        for x_, y_, o in zip(x, y, ok):
            if y0 <= y_ - ya < y0 + n: cv2.circle(b, (int(x_), int(y_ - ya - y0)), 2, (0, 170, 0) if o else (0, 0, 255), -1)
        for x_, y_ in G[q.gi].pts[::2]:
            if y0 <= y_ - ya < y0 + n: cv2.circle(c, (int(x_), int(y_ - ya - y0)), 1, [(220, 60, 0), (180, 0, 180), (0, 140, 220)][j], -1)
    t = f"{wid} {ya}: " + "; ".join(f"P {q.P:.2f} R {q.R:.2f} f {q.s:.2f}" for q in g.head(3).itertuples()); cv2.putText(b, t, (6, 18), 0, 0.5, (255, 255, 255), 4); cv2.putText(b, t, (6, 18), 0, 0.5, (0, 0, 0), 1); v = np.concatenate([im, np.zeros((n, 6, 3), np.uint8), b, np.zeros((n, 6, 3), np.uint8), c], 1); s = 1900 / v.shape[1]; out.append(cv2.resize(v, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
cv2.imwrite(O, np.concatenate(out, 0)); print(O)
