"""draw the curves of a test well without strokes, with the accepted joins in red:  viz_join.py <out png> <wid:ya[:rows]> ...   (env as the test build)"""
import sys, os
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/diag/L1_metric")
import numpy as np, cv2
import alt_var, build_test as BT
from lib import store
V = BT.V; L = V.L; P = "/workspace/scratch/fx/join_p2_t"; COL = [(200, 90, 20), (30, 150, 30), (190, 30, 190), (0, 150, 200), (120, 60, 0)]
out = []
for a in sys.argv[2:]:
    wid, ya = a.split(":")[0], int(a.split(":")[1]); n = int(a.split(":")[2]) if a.count(":") > 1 else 700; w = next(x for x in L.windows_of(wid, V.KM[wid]) if int(x["ya"]) == ya); st = store.open_store(wid); im = st.rows(ya, min(st.shape[0], ya + n))[:, :, ::-1].copy(); st.close(); b = im.copy(); J = np.load(f"{P}/{wid}.npy"); J = J[J[:, 0] == ya]; nj = 0
    for c in L.wc_ident(w, max_jump=256.0, max_gap=8):
        k = c["k"]
        for p in c["parts"]: cv2.polylines(b, [np.rint(np.asarray(p) - [0, ya]).astype(np.int32).reshape(-1, 1, 2)], False, COL[k % 5], 2, cv2.LINE_AA)
        lo, hi = w["lo"][k].astype(float), w["hi"][k].astype(float)
        for r in J[(J[:, 1] == k)]:
            r0, r1 = int(r[2]), int(r[3]); right = lo[r1] > hi[r0]; x0 = 2 * (hi[r0] if right else lo[r0]); x1 = 2 * (lo[r1] if right else hi[r1]); col = (0, 0, 255) if r[4] >= 0.4 else (170, 170, 170); cv2.line(b, (int(x0), 2 * r0), (int(x1), 2 * r1), col, 2); nj += (r[4] >= 0.4) and 2 * r0 < n
    cv2.putText(b, f"{wid} y {ya}: {nj} joins accepted (red), grey = refused", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 4); cv2.putText(b, f"{wid} y {ya}: {nj} joins accepted (red), grey = refused", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    v = np.concatenate([im, np.zeros((im.shape[0], 8, 3), np.uint8), b], 1); s = 1600 / v.shape[1]; out.append(cv2.resize(v, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR))
cv2.imwrite(sys.argv[1], np.concatenate(out, 0)); print(sys.argv[1])
