"""scan | submitted kept curves | new kept curves (added: blue, dropped: red in the middle picture) for test scans, window with the largest change.   viz_td.py <out png> <rows> <new s52 dir> <new s24 dir> <wid> ..."""
import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd, cv2
from lib import infer, store, data
O, RW, N52, N24 = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]; F = "/workspace/scratch/fs"; md = data.test_table().set_index("id")["mode"]; rows = []
def load(d, wid):
    t = pd.read_parquet(f"{d}/fusedf.parquet", columns=["id", "ya", "k", "f"], filters=[("id", "==", wid)]); m = {(int(a), int(b)): float(c) for a, b, c in zip(t.ya, t.k, t.f)}; out = {}
    for w in infer.load_dump(f"{d}/{wid}.npz"): out[int(w["ya"])] = [(m.get((int(w["ya"]), k), 0.), w["lo"][k].astype(float), w["hi"][k].astype(float)) for k in range(len(w["prob"]))]
    return out
def same(a, b): ok = (a[1] >= 0) & (b[1] >= 0); return ok.sum() > .5 * min((a[1] >= 0).sum(), (b[1] >= 0).sum()) and np.mean(np.abs((a[1] + a[2] - b[1] - b[2])[ok]) <= 6) > .6
def draw(im, c, ya, y0, col, lw):
    cx = c[1] + c[2] + .5; ok = c[1] >= 0; y = ya + .9 + 2. * np.arange(len(cx)) - y0; i = np.flatnonzero(ok); br = np.flatnonzero((np.diff(i) > 3) | (np.abs(np.diff(cx[i])) > 400)) + 1
    for s in np.split(i, br):
        if len(s) > 1: cv2.polylines(im, [np.rint(np.column_stack([cx[s], y[s]])).astype(np.int32).reshape(-1, 1, 2)], False, col, lw, cv2.LINE_AA)
for wid in sys.argv[5:]:
    bw = md[wid] == "bw"; a, b = load(f"{F}/s24_fuse5g/mtest/d" if bw else f"{F}/s52a_1_t/mtest/d", wid), load(N24 if bw else N52, wid); best = None
    for ya in a:
        A = [c for c in a[ya] if c[0] >= .35]; B = [c for c in b.get(ya, []) if c[0] >= .35]; ad = [c for c in B if not any(same(c, d) for d in A)]; dr = [c for c in A if not any(same(c, d) for d in B)]; v = len(ad) + len(dr)
        if best is None or v > best[0]: best = (v, ya, A, B, ad, dr)
    v, ya, A, B, ad, dr = best; st = store.open_store(wid); H, W = st.shape[:2]; y0 = int(min(max(0, ya + 800 - RW // 2), max(0, H - RW))); im = np.ascontiguousarray(st.rows(y0, min(H, y0 + RW))); im = np.repeat(im, 3, 2) if im.shape[2] == 1 else im[:, :, :3][:, :, ::-1].copy(); st.close(); p = cv2.addWeighted(im, .45, np.full_like(im, 255), .55, 0); q = p.copy(); lw = max(2, W // 450); ida, idb = {id(c) for c in dr}, {id(c) for c in ad}
    for c in A: draw(p, c, ya, y0, (0, 0, 230) if id(c) in ida else (0, 150, 0), lw)
    for c in B: draw(q, c, ya, y0, (230, 90, 0) if id(c) in idb else (0, 150, 0), lw)
    t = np.concatenate([im, np.zeros((im.shape[0], 6, 3), np.uint8), p, np.zeros((im.shape[0], 6, 3), np.uint8), q], 1); t = cv2.resize(t, (1900, int(t.shape[0] * 1900 / t.shape[1])), interpolation=cv2.INTER_AREA); cv2.putText(t, f"{wid} {md[wid]} W{W} y{y0} kept {len(A)} -> {len(B)} | dropped f_new {[round(max([d[0] for d in b.get(ya, []) if same(c, d)] or [0]), 2) for c in dr]} | added f_old {[round(max([d[0] for d in a[ya] if same(c, d)] or [0]), 2) for c in ad]}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 200), 1, cv2.LINE_AA); rows.append(cv2.copyMakeBorder(t, 0, 5, 0, 0, cv2.BORDER_CONSTANT, value=(60, 60, 60)))
im = np.concatenate(rows, 0); cv2.imwrite(O, im); print(O, im.shape)
