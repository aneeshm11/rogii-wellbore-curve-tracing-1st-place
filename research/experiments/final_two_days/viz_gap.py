import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, cv2
from lib import store
O = sys.argv[1]; T = []
for a in sys.argv[2:]:
    w, y = a.split(":"); y = int(y); st = store.open_store(w); H, W = st.shape[:2]; im = st.rows(max(0, y - 60), min(H, y + 60)); st.close(); im = (np.repeat(im, 3, 2) if im.shape[2] == 1 else im[:, :, :3][:, :, ::-1])[:, :620].copy(); im = cv2.resize(im, None, fx=1.5, fy=3, interpolation=cv2.INTER_NEAREST)
    for r in range(0, 120, 10): cv2.putText(im, str(max(0, y - 60) + r), (2, r * 3 + 10), cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(im, w, (500, 14), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 0, 0), 1, cv2.LINE_AA); T.append(cv2.copyMakeBorder(im, 0, 6, 0, 6, cv2.BORDER_CONSTANT, value=(60, 60, 60)))
h = max(t.shape[0] for t in T); w_ = max(t.shape[1] for t in T); T = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, w_ - t.shape[1], cv2.BORDER_CONSTANT, value=(60, 60, 60)) for t in T]; rows = [np.concatenate(T[i:i + 2] + ([np.full_like(T[0], 60)] if len(T[i:i + 2]) < 2 else []), 1) for i in range(0, len(T), 2)]; im = np.concatenate(rows, 0); cv2.imwrite(O, im); print(O, im.shape)
