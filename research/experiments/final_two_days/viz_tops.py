import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, cv2
from lib import store
O, NC, RW, HT, ID = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:]; T = []; w_ = int(1900 / NC)
for w in ID:
    st = store.open_store(w); H, W = st.shape[:2]; n = int(min(H, RW * max(1.0, W / 1700))); a = st.rows(0, n); st.close(); t = (np.repeat(a, 3, 2) if a.shape[2] == 1 else a[:, :, :3][:, :, ::-1]).copy(); t = cv2.resize(t, (w_ - 4, max(1, min(HT, int(n * (w_ - 4) / W)))), interpolation=cv2.INTER_AREA); t = cv2.copyMakeBorder(t, 13, max(0, HT - t.shape[0]), 0, 4, cv2.BORDER_CONSTANT, value=(70, 70, 70)); cv2.putText(t, f"{w} {W}", (2, 10), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1, cv2.LINE_AA); T.append(t)
h = max(t.shape[0] for t in T); T = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(70, 70, 70)) for t in T]
while len(T) % NC: T.append(np.full_like(T[0], 70))
im = np.concatenate([np.concatenate(T[i:i + NC], 1) for i in range(0, len(T), NC)], 0); cv2.imwrite(O, im); print(O, im.shape)
