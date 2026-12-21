"""Annotation overlay on labelled scans of the repeated-track family:  viz_ann.py <wid:y0[:rows]> ...  -> fx/viz/ann_<wid>_<y0>.png
left: the scan, right: the scan with the annotated curves (one colour each) and the zone (grey band limits)."""
import sys
sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, cv2
from lib import store, imio
COL = [(40, 40, 230), (230, 90, 30), (30, 160, 30), (200, 30, 200), (0, 170, 220), (120, 60, 0), (150, 0, 90), (90, 90, 90)]
for a in sys.argv[1:]:
    wid, y0 = a.split(":")[0], int(a.split(":")[1]); rows = int(a.split(":")[2]) if a.count(":") > 1 else 900
    st = store.open_store(wid); H, W, C = st.shape; y1 = min(H, y0 + rows); base = st.rows(y0, y1)[:, :, ::-1].copy(); st.close()
    curves, zone = imio.load_ann(wid); b = base.copy(); n = 0; keys = []
    for z in np.asarray(zone).reshape(-1, 4):
        x0, x1 = sorted((float(z[0]), float(z[2])))
        for xx in (x0, x1):
            cv2.line(b, (int(round(xx)), 0), (int(round(xx)), b.shape[0] - 1), (160, 160, 160), 2)
    for ci, c in enumerate(curves):
        hit = False
        for part in c:
            p = np.asarray(part, float)
            if len(p) < 2: continue
            idx = np.flatnonzero((p[:, 1] >= y0) & (p[:, 1] <= y1))
            if len(idx) < 2: continue
            for rr in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                if len(rr) >= 2:
                    q = p[rr[0]:rr[-1] + 1].copy(); q[:, 1] -= y0
                    cv2.polylines(b, [np.rint(q).astype(np.int32).reshape(-1, 1, 2)], False, COL[ci % len(COL)], 2, cv2.LINE_AA); hit = True
        n += hit
    keys = [np.round(np.asarray(zone).reshape(-1, 4)[0]).astype(int).tolist()] if len(np.asarray(zone).reshape(-1, 4)) else []
    t = f"{wid} y {y0}: {n} annotated curves in view (of {len(curves)}) | keys {keys[:8]}"
    cv2.putText(b, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 4, cv2.LINE_AA); cv2.putText(b, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    out = np.concatenate([base, np.zeros((base.shape[0], 12, 3), np.uint8), b], 1)
    s = min(1.0, 2000 / out.shape[1]); out = cv2.resize(out, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else out
    p = f"/workspace/scratch/fx/viz/ann_{wid}_{y0}.png"; cv2.imwrite(p, out); print(p, out.shape, t)
