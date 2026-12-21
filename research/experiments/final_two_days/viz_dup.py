import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, cv2
from lib import store
O = sys.argv[1]; P = [a.split(":") for a in sys.argv[2:]]; T = []
for a, b in P:
    r = []
    for w in (a, b):
        st = store.open_store(w); H, W = st.shape[:2]; y = int(.5 * H); im = st.rows(y, y + int(700 * W / 1700)); st.close(); im = (np.repeat(im, 3, 2) if im.shape[2] == 1 else im[:, :, :3][:, :, ::-1]).copy(); im = cv2.resize(im, (940, 387), interpolation=cv2.INTER_AREA); cv2.putText(im, w, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 220), 1, cv2.LINE_AA); r.append(im)
    T.append(np.concatenate([r[0], np.zeros((387, 8, 3), np.uint8), r[1]], 1)); T.append(np.full((6, T[-1].shape[1], 3), 60, np.uint8))
im = np.concatenate(T, 0); cv2.imwrite(O, im); print(O, im.shape)
