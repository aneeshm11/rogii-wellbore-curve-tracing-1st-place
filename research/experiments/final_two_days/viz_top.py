import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, cv2
from lib import store
O, NC, RW, ID = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]; T = []
for w in ID:
    st = store.open_store(w); H, W = st.shape[:2]; a = st.rows(0, min(H, RW)); b = st.rows(max(0, H - RW // 2), H); st.close(); f = lambda im: (np.repeat(im, 3, 2) if im.shape[2] == 1 else im[:, :, :3][:, :, ::-1]).copy(); t = np.concatenate([f(a), np.full((10, W, 3), (0, 0, 255), np.uint8), f(b)], 0); w_ = int(1900 / NC); t = cv2.resize(t, (w_ - 5, int(t.shape[0] * (w_ - 5) / W)), interpolation=cv2.INTER_AREA); cv2.putText(t, f"{w} W{W} H{H}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 4, cv2.LINE_AA); cv2.putText(t, f"{w} W{W} H{H}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 200), 1, cv2.LINE_AA); T.append(t)
rows = []
for i in range(0, len(T), NC):
    t = T[i:i + NC]; h = max(x.shape[0] for x in t); t = [cv2.copyMakeBorder(x, 0, h - x.shape[0] + 6, 0, 5, cv2.BORDER_CONSTANT, value=(60, 60, 60)) for x in t]
    while len(t) < NC: t.append(np.full_like(t[0], 60))
    rows.append(np.concatenate(t, 1))
im = np.concatenate(rows, 0); cv2.imwrite(O, im); print(O, im.shape)
