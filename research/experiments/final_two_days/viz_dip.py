"""windows with kept curves that only dip into the annotated zone:  viz_dip.py <out> <wid:ya:y0:rows> ...   zone = green band edges, dipping curves red, correct curves blue, idle grey"""
import sys; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); O = sys.argv[1]; A_ = sys.argv[2:]; sys.argv = ["x"]
import numpy as np, pandas as pd, cv2
import variants_g1 as V
from lib import store
L = V.L; M = L.official(); sol = L.sol_b12().set_index("id"); T = pd.read_parquet("/workspace/scratch/fx/poke_tab.parquet"); out = []
for a in A_:
    wid, ya, y0, n = a.split(":")[0], *map(int, a.split(":")[1:]); g = T[(T.id == wid) & (T.ya == ya)]; w = next(x for x in L.windows_of(wid, V.KM[wid]) if int(x["ya"]) == ya); st = store.open_store(wid); im = st.rows(ya + y0, min(st.shape[0], ya + y0 + n))[:, :, ::-1].copy(); st.close(); n = im.shape[0]; b = (255 - (255 - im.astype(int)) // 2).astype(np.uint8)
    for c in L.wc_ident(w, max_jump=256.0, max_gap=8):
        q = g[g.k == c["k"]]; cls = q.cls.iloc[0] if len(q) else "idle"; col, t = {"dip": ((0, 0, 255), 2), "paired": ((230, 90, 0), 1), "idle": ((150, 150, 150), 1), "spurious inside": ((200, 0, 200), 1)}[cls]
        for p in c["parts"]: cv2.polylines(b, [np.rint(np.asarray(p) - [0, ya + y0]).astype(np.int32).reshape(-1, 1, 2)], False, col, t, cv2.LINE_AA)
    for x0, y0_, x1, y1 in np.asarray(M._parse_zone(sol.zone[wid]), float):
        if y1 > ya + y0 and y0_ < ya + y0 + n: ov = b.copy(); cv2.rectangle(ov, (int(x0), max(0, int(y0_ - ya - y0))), (int(x1), min(n, int(y1 - ya - y0))), (120, 230, 120), -1); b = cv2.addWeighted(ov, 0.25, b, 0.75, 0)
    cv2.putText(b, f"{wid} {ya}: red = dips, blue = correct, grey = idle", (6, 18), 0, 0.5, (0, 0, 0), 1); v = np.concatenate([im, np.zeros((n, 6, 3), np.uint8), b], 1); s = 1800 / v.shape[1]; out.append(cv2.resize(v, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR))
cv2.imwrite(O, np.concatenate(out, 0)); print(O)
