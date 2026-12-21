"""zoom on one partly annotated curve: scan (x6) | same with the annotated rows marked at the left edge (blue) and our path's rows without annotation (red).  zoom_pair.py <out> <wid:ya> ..."""
import sys; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); O = sys.argv[1]; A_ = sys.argv[2:]; sys.argv = ["x"]
import numpy as np, pandas as pd, cv2
import variants_g1 as V
from lib import store
L = V.L; M = L.official(); sol = L.sol_b12().set_index("id"); P = pd.read_parquet("/workspace/scratch/fx/rd/pairs.parquet"); out = []
for a in A_:
    wid, ya = a.split(":")[0], int(a.split(":")[1]); q = P[(P.id == wid) & (P.ya == ya)].sort_values("P").iloc[0]; w = next(x for x in L.windows_of(wid, V.KM[wid]) if int(x["ya"]) == ya); k = int(q.k); lo, hi = w["lo"][k].astype(float), w["hi"][k].astype(float); r = np.flatnonzero(lo >= 0)
    zone = np.asarray(M._parse_zone(sol.zone[wid]), float); zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + 1600); zc = zc[zc[:, 3] > zc[:, 1]]; G = M._Parts(M._parse_curves(sol.curves[wid], ValueError, "gt")).window(zc); g = G[int(q.gi)]
    x = lo[r] + hi[r] + 0.5; y = ya + 0.9 + 2 * r; ok = np.isfinite(g.tree.query(np.column_stack([x, y]), distance_upper_bound=4.0)[0]); d = np.flatnonzero(np.diff(ok.astype(int)) != 0); c = int(r[d[len(d) // 2]]) if len(d) else int(r[len(r) // 2]); r0 = max(int(r[0]), c - 60); sel = (r >= r0) & (r < r0 + 120); cx = int(np.median(x[sel])); x0 = max(0, cx - 60); st = store.open_store(wid); im = st.rows(ya + 2 * r0, min(st.shape[0], ya + 2 * r0 + 240))[:, x0:x0 + 120, ::-1].copy(); st.close(); z = cv2.resize(im, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST); b = z.copy()
    for rr, o in zip(r[sel], ok[sel]): yy = int((2 * rr - 2 * r0) * 5); cv2.rectangle(b, (0, yy), (22, yy + 9), (230, 90, 0) if o else (0, 0, 255), -1)
    cv2.putText(b, f"{wid} {ya} P {q.P:.2f} R {q.R:.2f}", (30, 16), 0, 0.5, (0, 0, 0), 1); v = np.concatenate([z, np.zeros((z.shape[0], 6, 3), np.uint8), b], 1); out.append(v)
h = min(v.shape[0] for v in out); cv2.imwrite(O, np.concatenate([np.concatenate([v[:h], np.full((h, 14, 3), 255, np.uint8)], 1) for v in out], 1)); print(O)
