"""Overlay of the built curves (base decode, with / without the repeated-track repair) on a test scan window.
  viz_test.py <wid> <y0> [rows=900]"""
import sys, os, json
sys.path.insert(0, "/workspace/scratch/diag/L1_metric"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, cv2
import l1lib as L
os.environ.setdefault("SUB_NDIGITS", "1")
L.PRED = "/workspace/scratch/diag/shared/best_test"
import variants_g1 as V
from lib import store
Z = "/workspace/scratch/fs/s52a_1_t/mtest/d"
wid, y0 = sys.argv[1], int(sys.argv[2]); nr = int(sys.argv[3]) if len(sys.argv) > 3 else 900
km = L.load_scores(f"{Z}/fusedf.parquet", "f")
V.KM = {wid: km[wid]}; L.PRED_OF[wid] = Z
PAL = [(230, 25, 75), (0, 130, 200), (60, 180, 75), (245, 130, 48), (145, 30, 180), (0, 180, 180), (240, 50, 230), (128, 128, 0)]
st = store.open_store(wid); img = st.rows(y0, y0 + nr).copy(); st.close()
panels = [img]
for rf in (False, True):
    V.SPEC = {"kind": "base", "repfix": rf, "dec": {"max_jump": 256.0, "max_gap": 8}}
    _, js, nv = V.build(wid)
    curves = json.loads(js); o = img.copy(); n_in = 0
    for ci, c in enumerate(curves):
        parts, cur = [], []
        for p in c:
            if p is None:
                if cur: parts.append(cur); cur = []
            else:
                cur.append(p)
        if cur: parts.append(cur)
        hit = False
        for pp in parts:
            a = np.asarray(pp, float); m = (a[:, 1] >= y0 - 50) & (a[:, 1] <= y0 + nr + 50)
            if m.sum() < 2:
                continue
            q = a[m].copy(); q[:, 1] -= y0; hit = True
            cv2.polylines(o, [np.rint(q).astype(np.int32).reshape(-1, 1, 2)], False, PAL[ci % len(PAL)], 2, cv2.LINE_AA)
        n_in += hit
    cv2.putText(o, f"{'REPAIRED' if rf else 'CURRENT'}: {n_in} curves in view", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    panels.append(o)
sep = np.zeros((img.shape[0], 8, 3), np.uint8)
res = np.concatenate([panels[1], sep, panels[2]], 1)
sc = min(1.0, 2000 / res.shape[1]); res = cv2.resize(res, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
out = f"/workspace/scratch/fx/viz/rf_{wid}_{y0}.png"; cv2.imwrite(out, res[:, :, ::-1]); print(out, res.shape)
