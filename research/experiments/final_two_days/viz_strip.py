"""test windows with cut strips:  viz_strip.py <out> <wid:ya:y0:rows> ...   kept path blue, cut part red"""
import sys; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/scratch/diag/L1_metric"); O = sys.argv[1]; A_ = sys.argv[2:]; sys.argv = ["x"]
import numpy as np, cv2
import alt_var as AV, build_test as BT
from lib import store
V = BT.V; L = V.L; out = []
for a in A_:
    wid, ya, y0, n = a.split(":")[0], *map(int, a.split(":")[1:]); w = next(x for x in L.windows_of(wid, V.KM[wid]) if int(x["ya"]) == ya); P = np.load(f"/workspace/scratch/fx/strip_pu_t/{wid}.npy"); P = P[(P[:, 0] == ya) & (P[:, 4] >= .3)]; st = store.open_store(wid); im = st.rows(ya + y0, min(st.shape[0], ya + y0 + n))[:, :, ::-1].copy(); st.close(); n = im.shape[0]; b = (255 - (255 - im.astype(int)) // 2).astype(np.uint8); nc = 0
    for c in L.wc_ident(w, max_jump=256.0, max_gap=8):
        g = P[P[:, 1] == c["k"]]
        for p in c["parts"]: cv2.polylines(b, [np.rint(np.asarray(p) - [0, ya + y0]).astype(np.int32).reshape(-1, 1, 2)], False, (0, 0, 255) if len(g) else (150, 150, 150), 2 if len(g) else 1, cv2.LINE_AA)
        if len(g):
            nc += 1; lim = {int(r[2]): r[3] for r in g}
            for p in AV.clip_x(c["parts"], lim.get(0, -1e9), lim.get(1, 1e9)): cv2.polylines(b, [np.rint(np.asarray(p) - [0, ya + y0]).astype(np.int32).reshape(-1, 1, 2)], False, (230, 90, 0), 2, cv2.LINE_AA)
    cv2.putText(b, f"{wid} {ya}: {nc} curves trimmed (red = left out)", (6, 18), 0, 0.5, (0, 0, 0), 1); v = np.concatenate([im, np.zeros((n, 6, 3), np.uint8), b], 1); s = 1800 / v.shape[1]; out.append(cv2.resize(v, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR))
cv2.imwrite(O, np.concatenate(out, 0)); print(O)
