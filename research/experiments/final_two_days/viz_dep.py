"""scan and the in-zone part (red) of spurious curves whose body (gray-blue) lies outside the annotated zone (green tint = zone):  viz_dep.py <out> <spec> <wid:ya> ..."""
import sys, json; sys.path.insert(0, "/workspace/scratch/fx"); O, SP, A_ = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3:]; sys.argv = ["x"]
import numpy as np, cv2, fastscore as FS
from lib import store
V, M = FS.V, FS.M; FS.prep(); V.SPEC = SP; T = []
for a in A_:
    wid, ya, med, rows = a.split(":")[0], *[int(float(t)) for t in a.split(":")[1:]]; _, cur, _ = V.build(wid); z = np.asarray(M._parse_zone(FS.SOL[wid][1]), float); zc = z[(z[:, 3] > ya) & (z[:, 1] < ya + 1600)]; st = store.open_store(wid); H, W, C = st.shape
    best, bd = None, 1e9
    for c in cur:
        s, _p = M._sample_curve([np.asarray(p, float) for p in c if len(p) >= 2]); m = (s[:, 1] >= ya) & (s[:, 1] < ya + 1600)
        if m.sum() > 50 and abs(np.median(s[m, 0]) - med) < bd: bd = abs(np.median(s[m, 0]) - med); best = (c, s[m])
    c, s = best; ins = np.zeros(len(s), bool)
    for x0, y0, x1, y1 in zc: ins |= (s[:, 0] >= x0) & (s[:, 0] <= x1)
    y0 = int(max(ya, np.median(s[ins, 1]) - rows // 2)) if ins.any() else ya; xl, xr = int(max(0, s[:, 0].min() - 60)), int(min(W, s[:, 0].max() + 90)); im = st.rows(y0, min(H, y0 + rows)); st.close(); im = np.repeat(im, 3, 2) if im.shape[2] == 1 else im[:, :, :3][:, :, ::-1]; im = im[:, xl:xr].copy(); ov = im.copy()
    for x0, _, x1, _ in zc: a_, b_ = max(0, int(x0 - xl)), int(x1 - xl); ov[:, a_:b_] = (ov[:, a_:b_] * .8 + np.array([190, 255, 190]) * .2).astype(np.uint8) if b_ > a_ else ov[:, a_:b_]
    for p, i in zip(s, ins):
        if y0 <= p[1] < y0 + rows: cv2.circle(ov, (int(p[0] - xl), int(p[1] - y0)), 2, (0, 0, 255) if i else (200, 120, 60), -1)
    t = np.concatenate([im, np.zeros((im.shape[0], 5, 3), np.uint8), ov], 1); f = 640 / t.shape[1]; t = cv2.resize(t, (640, int(t.shape[0] * f)), interpolation=cv2.INTER_AREA); cv2.putText(t, f"{wid} y {y0} x {xl}", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 220), 1, cv2.LINE_AA); T.append(t)
h = max(t.shape[0] for t in T); T = [cv2.copyMakeBorder(t, 0, h - t.shape[0] + 4, 0, 6, cv2.BORDER_CONSTANT, value=(60, 60, 60)) for t in T]
while len(T) % 3: T.append(np.full_like(T[0], 60))
im = np.concatenate([np.concatenate(T[i:i + 3], 1) for i in range(0, len(T), 3)], 0); cv2.imwrite(O, im); print(O, im.shape)
