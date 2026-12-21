"""Before / after overlay of two submission files on a scan window:  viz_sub.py <zipA> <zipB> <wid:y0[:rows]> [<wid:y0[:rows]> ...]
Draws exactly what the files contain (official parser); one colour per curve; output fx/viz/sub_<wid>_<y0>.png"""
import sys, csv, io, zipfile, importlib.util
sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, cv2
from lib import store
csv.field_size_limit(1 << 31)
sp = importlib.util.spec_from_file_location("official_metric", "/workspace/rogii/data/metric.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
jobs = [(a.split(":")[0], int(a.split(":")[1]), int(a.split(":")[2]) if a.count(":") > 1 else 900) for a in sys.argv[3:]]
want = {j[0] for j in jobs}
def get(p):
    out = {}
    with zipfile.ZipFile(p) as z, z.open(z.namelist()[0]) as fh:
        r = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", newline="")); next(r)
        for wid, js in r:
            if wid in want:
                out[wid] = M._parse_curves(js, M.ParticipantVisibleError, f"well {wid}")
                if len(out) == len(want): break
    return out
A, B = get(sys.argv[1]), get(sys.argv[2])
COL = [(40, 40, 230), (230, 90, 30), (30, 160, 30), (200, 30, 200), (0, 170, 220), (120, 60, 0), (150, 0, 90), (90, 90, 90)]
def draw(img, curves, y0, y1):
    n = 0
    for ci, c in enumerate(curves):
        hit = False
        for piece in c:
            p = np.asarray(piece, float)
            if len(p) < 2: continue
            m = (p[:, 1] >= y0 - 2) & (p[:, 1] <= y1 + 2)
            if m.sum() < 2: continue
            idx = np.flatnonzero(m); runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
            for rr in runs:
                if len(rr) < 2: continue
                q = p[rr[0]:rr[-1] + 1].copy(); q[:, 1] -= y0
                cv2.polylines(img, [np.rint(q).astype(np.int32).reshape(-1, 1, 2)], False, COL[ci % len(COL)], 2, cv2.LINE_AA); hit = True
        n += hit
    return n
for wid, y0, rows in jobs:
    st = store.open_store(wid); H, W, C = st.shape; y1 = min(H, y0 + rows); base = st.rows(y0, y1)[:, :, ::-1].copy(); st.close()
    a = base.copy(); b = base.copy(); na = draw(a, A[wid], y0, y1); nb = draw(b, B[wid], y0, y1)
    for im, t in ((a, f"CURRENT {wid} y {y0}: {na} curves in view (of {len(A[wid])})"), (b, f"SINGLE-COPY: {nb} curves in view (of {len(B[wid])})")):
        cv2.putText(im, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 4, cv2.LINE_AA); cv2.putText(im, t, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    out = np.concatenate([a, np.zeros((a.shape[0], 12, 3), np.uint8), b], 1)
    s = min(1.0, 2000 / out.shape[1]); out = cv2.resize(out, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else out
    p = f"/workspace/scratch/fx/viz/sub_{wid}_{y0}.png"; cv2.imwrite(p, out); print(p, out.shape, "| curves in view", na, "->", nb)
