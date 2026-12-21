"""test wells under a build spec: scan | our curves (one colour per curve):  viz_test.py <out> <cols> <rows per tile> '<spec>' <wid[:row]> ...   env as build_sh.sh"""
import sys, json; O, NC, RW = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); SP = json.loads(sys.argv[4]); ID = sys.argv[5:]; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); sys.argv = ["x"]
import numpy as np, cv2
from multiprocessing import get_context
import alt_var, build_test as B
from lib import store
V = B.V; V.SPEC = SP; C = [(0, 0, 230), (0, 150, 0), (230, 90, 0), (200, 0, 200), (0, 140, 255), (160, 160, 0), (90, 60, 20), (0, 0, 120)]
def tile(a):
    wid, _, r = a.partition(":"); _, cur, _ = V.build(wid); cur = B.M._parse_curves(cur, ValueError, wid) if isinstance(cur, str) else cur; cur = [c for c in cur if len(c)]; st = store.open_store(wid); H, W = st.shape[:2]; y0 = int(r) if r else int(H * .4); y0 = max(0, min(H - RW, y0)); im = st.rows(y0, min(H, y0 + RW)); st.close(); im = np.repeat(im, 3, 2) if im.shape[2] == 1 else im[:, :, :3][:, :, ::-1]; im = im.copy(); p_ = cv2.addWeighted(im, .35, np.full_like(im, 255), .65, 0); n = 0
    for i, c in enumerate(cur):
        hit = False
        for p in c:
            p = np.asarray(p, float)
            if len(p) >= 2 and p[:, 1].max() >= y0 and p[:, 1].min() < y0 + RW: cv2.polylines(p_, [np.rint(p - [0, y0]).astype(np.int32).reshape(-1, 1, 2)], False, C[n % 8], max(2, W // 500), cv2.LINE_AA); hit = True
        n += hit
    t = np.concatenate([im, np.zeros((im.shape[0], 8, 3), np.uint8), p_], 1); w_ = int(1900 / NC); t = cv2.resize(t, (w_, max(1, int(t.shape[0] * w_ / t.shape[1]))), interpolation=cv2.INTER_AREA); lab = f"{wid} W{W} y{y0} curves here {n}"
    cv2.putText(t, lab, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 3, cv2.LINE_AA); cv2.putText(t, lab, (4, 12), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 180), 1, cv2.LINE_AA); return t
if __name__ == "__main__":
    with get_context("fork").Pool(min(8, len(ID))) as pool: T = pool.map(tile, ID, chunksize=1)
    rows = []
    for i in range(0, len(T), NC):
        t = T[i:i + NC]; h = max(x.shape[0] for x in t); t = [cv2.copyMakeBorder(x, 0, h - x.shape[0] + 5, 0, 5, cv2.BORDER_CONSTANT, value=(60, 60, 60)) for x in t]
        while len(t) < NC: t.append(np.full_like(t[0], 60))
        rows.append(np.concatenate(t, 1))
    im = np.concatenate(rows, 0); cv2.imwrite(O, im); print(O, im.shape)
