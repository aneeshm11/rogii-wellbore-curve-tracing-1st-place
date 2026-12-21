"""plain scan crops at three heights:  viz_raw.py <out> <cols> <rows> <wid> ..."""
import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, cv2
from lib import store
O, NC, RW, ID = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]; T = []
for w in ID:
    st = store.open_store(w); H, W = st.shape[:2]; P = []
    for q in (.3, .6):
        y = int(H * q); im = st.rows(y, min(H, y + RW)); im = np.repeat(im, 3, 2) if im.shape[2] == 1 else im[:, :, :3][:, :, ::-1]; P += [im.copy(), np.zeros((im.shape[0], 8, 3), np.uint8)]
    st.close(); h = min(p.shape[0] for p in P); t = np.concatenate([p[:h] for p in P], 1); w_ = int(1900 / NC); t = cv2.resize(t, (w_, max(1, int(h * w_ / t.shape[1]))), interpolation=cv2.INTER_AREA); cv2.putText(t, f"{w} W{W}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 4, cv2.LINE_AA); cv2.putText(t, f"{w} W{W}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 200), 1, cv2.LINE_AA); T.append(t)
rows = []
for i in range(0, len(T), NC):
    t = T[i:i + NC]; h = max(x.shape[0] for x in t); t = [cv2.copyMakeBorder(x, 0, h - x.shape[0] + 5, 0, 5, cv2.BORDER_CONSTANT, value=(60, 60, 60)) for x in t]
    while len(t) < NC: t.append(np.full_like(t[0], 60))
    rows.append(np.concatenate(t, 1))
im = np.concatenate(rows, 0); cv2.imwrite(O, im); print(O, im.shape)
