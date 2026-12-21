"""pieces of the submitted curves near a track edge, every piece in its own colour:  viz_comb.py <zip> <out> <scale> <wid:y0:rows:x0:x1> ..."""
import sys, csv, io, zipfile, importlib.util; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, cv2
from lib import store
csv.field_size_limit(1 << 31); sp = importlib.util.spec_from_file_location("official_metric", "/workspace/rogii/data/metric.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
Z, O, SC = sys.argv[1], sys.argv[2], int(sys.argv[3]); J = [(a.split(":")[0], *map(int, a.split(":")[1:])) for a in sys.argv[4:]]; want = {j[0] for j in J}; A = {}
with zipfile.ZipFile(Z) as z, z.open(z.namelist()[0]) as fh:
    r = csv.reader(io.TextIOWrapper(fh, encoding="utf-8", newline="")); next(r)
    for wid, js in r:
        if wid in want:
            A[wid] = M._parse_curves(js, M.ParticipantVisibleError, wid)
            if len(A) == len(want): break
COL = [(30, 30, 230), (230, 110, 20), (20, 150, 20), (190, 20, 190), (0, 160, 220), (110, 60, 0)]; T = []
for wid, y0, n, x0, x1 in J:
    st = store.open_store(wid); H, W, C = st.shape; im = st.rows(y0, min(H, y0 + n)); st.close(); im = np.repeat(im, 3, 2) if im.shape[2] == 1 else im[:, :, :3][:, :, ::-1]; im = cv2.resize(im[:, x0:x1].copy(), None, fx=SC, fy=SC, interpolation=cv2.INTER_NEAREST); ov = cv2.addWeighted(im, .4, np.full_like(im, 255), .6, 0); k = 0
    for c in A[wid]:
        for p in c:
            p = np.asarray(p, float)
            if len(p) < 2 or p[:, 1].max() < y0 or p[:, 1].min() > y0 + n or p[:, 0].max() < x0 or p[:, 0].min() > x1 or np.ptp(p[:, 1]) < .5 and len(p) > 6: continue
            q = np.column_stack([(p[:, 0] - x0 + .5) * SC, (p[:, 1] - y0 + .5) * SC]); cv2.polylines(ov, [np.rint(q).astype(np.int32).reshape(-1, 1, 2)], False, COL[k % 6], 2, cv2.LINE_AA); k += 1
    cv2.putText(ov, f"{wid} y {y0} x {x0}: {k} pieces", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 0), 1, cv2.LINE_AA); T.append(np.concatenate([im, np.zeros((im.shape[0], 5, 3), np.uint8), ov, np.zeros((im.shape[0], 14, 3), np.uint8)], 1))
h = max(t.shape[0] for t in T); im = np.concatenate([cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in T], 1); cv2.imwrite(O, im); print(O, im.shape)
