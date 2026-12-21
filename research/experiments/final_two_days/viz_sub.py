"""draws the curves of finished submission files on the test scans (every curve another colour, strokes included): scan | file A | file B.   viz_sub.py <out png> <rows> <zip A> <zip B> <wid[:y0]> ..."""
import sys, csv, json, zipfile, io; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, cv2
from lib import store
O, RW, ZA, ZB = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]; Q = [(a.split(":")[0], int(a.split(":")[1]) if ":" in a else None) for a in sys.argv[5:]]; want = {w for w, _ in Q}; csv.field_size_limit(1 << 31); C = [(0, 0, 220), (0, 140, 0), (200, 60, 0), (180, 0, 180), (0, 140, 200), (120, 120, 0), (90, 60, 200), (0, 90, 90), (60, 60, 60), (160, 100, 40)]
def get(p):
    out = {}
    with zipfile.ZipFile(p) as z, z.open("submission.csv") as f:
        r = csv.reader(io.TextIOWrapper(f, encoding="utf-8", newline="")); next(r)
        for w, js in r:
            if w in want: out[w] = json.loads(js)
            if len(out) == len(want): break
    return out
D = [get(ZA), get(ZB)]; rows = []
for wid, y0 in Q:
    st = store.open_store(wid); H, W = st.shape[:2]; y0 = int(min(max(0, (H // 2) if y0 is None else y0), max(0, H - RW))); im = np.ascontiguousarray(st.rows(y0, min(H, y0 + RW))); im = np.repeat(im, 3, 2) if im.shape[2] == 1 else im[:, :, :3][:, :, ::-1].copy(); st.close(); T = [im]
    for d in D:
        p = cv2.addWeighted(im, .4, np.full_like(im, 255), .6, 0); n = 0
        for i, c in enumerate(d[wid]):
            part = []; hit = False
            for q in c + [None]:
                if q is None:
                    if len(part) > 1:
                        a = np.array(part, float)
                        if a[:, 1].max() >= y0 and a[:, 1].min() <= y0 + RW: cv2.polylines(p, [np.rint(a - [0, y0]).astype(np.int32).reshape(-1, 1, 2)], False, C[i % len(C)], max(1, W // 700), cv2.LINE_AA); hit = True
                    part = []
                else: part.append(q)
            n += hit
        cv2.putText(p, f"{n} curves here, {len(d[wid])} in the well", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, max(.5, W / 1800), (0, 0, 200), 2, cv2.LINE_AA); T += [np.zeros((im.shape[0], 6, 3), np.uint8), p]
    t = np.concatenate(T, 1); t = cv2.resize(t, (1900, int(t.shape[0] * 1900 / t.shape[1])), interpolation=cv2.INTER_AREA); cv2.putText(t, f"{wid} W{W} H{H} y{y0}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (200, 0, 0), 1, cv2.LINE_AA); rows.append(cv2.copyMakeBorder(t, 0, 5, 0, 0, cv2.BORDER_CONSTANT, value=(60, 60, 60)))
im = np.concatenate(rows, 0); cv2.imwrite(O, im); print(O, im.shape)
