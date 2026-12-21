"""contact sheet: scan next to our submitted curves:  viz_low.py <zip> <out> <cols> <wid:y0:rows> ..."""
import sys, csv, io, zipfile, importlib.util; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, cv2
from lib import store
csv.field_size_limit(1 << 31); sp = importlib.util.spec_from_file_location("official_metric", "/workspace/rogii/data/metric.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
Z, O, NC = sys.argv[1], sys.argv[2], int(sys.argv[3]); J = [(a.split(":")[0], int(a.split(":")[1]), int(a.split(":")[2])) for a in sys.argv[4:]]; want = {j[0] for j in J}; A = {}
with zipfile.ZipFile(Z) as z, z.open(z.namelist()[0]) as fh:
    r = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", newline="")); next(r)
    for wid, js in r:
        if wid in want:
            A[wid] = M._parse_curves(js, M.ParticipantVisibleError, wid)
            if len(A) == len(want): break
COL = [(40, 40, 230), (230, 90, 30), (30, 160, 30), (200, 30, 200), (0, 170, 220), (120, 60, 0), (150, 0, 90), (90, 90, 90), (0, 100, 255), (180, 160, 0)]; tiles = []
for wid, y0, rows in J:
    st = store.open_store(wid); H, W, C = st.shape; y0 = max(0, min(y0, H - rows)); im = st.rows(y0, min(H, y0 + rows)); st.close(); im = np.repeat(im, 3, 2) if im.shape[2] == 1 else im[:, :, :3][:, :, ::-1]; im = im.copy(); ov = cv2.addWeighted(im, .45, np.full_like(im, 255), .55, 0); n = 0
    for ci, c in enumerate(A[wid]):
        hit = False
        for piece in c:
            p = np.asarray(piece, float)
            if len(p) < 2: continue
            m = (p[:, 1] >= y0 - 2) & (p[:, 1] <= y0 + rows + 2)
            if m.sum() < 2: continue
            idx = np.flatnonzero(m)
            for rr in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                if len(rr) < 2: continue
                q = p[rr].copy(); q[:, 1] -= y0; cv2.polylines(ov, [np.rint(q).astype(np.int32).reshape(-1, 1, 2)], False, COL[ci % len(COL)], 2, cv2.LINE_AA); hit = True
        n += hit
    t = np.concatenate([im, np.zeros((im.shape[0], 6, 3), np.uint8), ov], 1); s = 780 / t.shape[1]; t = cv2.resize(t, (780, int(t.shape[0] * s)), interpolation=cv2.INTER_AREA); cv2.putText(t, f"{wid} y {y0} W {W}: {n} curves", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 3, cv2.LINE_AA); cv2.putText(t, f"{wid} y {y0} W {W}: {n} curves", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 200), 1, cv2.LINE_AA); tiles.append(t)
h = max(t.shape[0] for t in tiles); tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0] + 6, 0, 8, cv2.BORDER_CONSTANT, value=(60, 60, 60)) for t in tiles]
while len(tiles) % NC: tiles.append(np.full_like(tiles[0], 60))
im = np.concatenate([np.concatenate(tiles[i:i + NC], 1) for i in range(0, len(tiles), NC)], 0); cv2.imwrite(O, im); print(O, im.shape)
