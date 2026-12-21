"""rows of a scan that are uniform (all pixels equal / nearly equal): cumulative count against the measured shift of the annotation"""
import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from lib import store
X = "/workspace/scratch/fx"; d = pd.read_parquet(f"{X}/scalefit_zero.parquet")
def rows(w):
    st = store.open_store(w); H, W, C = st.shape; R = []
    for y in range(0, H, 8192):
        im = st.rows(y, min(H, y + 8192)).astype(np.int16); R.append(np.stack([np.ptp(im, axis=1).max(1), im.std(1).max(1), im.mean((1, 2)), np.ptp(np.quantile(im.mean(2), [.02, .98], axis=1), axis=0)], 1))
    st.close(); return np.concatenate(R), (H, W, C)
for w in ("eaa27040", "d0ea76a6", "cb303437", "d59f481c", "c59991a6", "cc24f6f3", "dbd11721"):
    r, sh = rows(w); t = d[(d.id == w) & (d.ncc >= .9)].sort_values("y_ann"); print(w, sh, "rows with range 0:", int((r[:, 0] == 0).sum()), "<= 8:", int((r[:, 0] <= 8).sum()), "<= 24:", int((r[:, 0] <= 24).sum()), "<= 60:", int((r[:, 0] <= 60).sum()), "std < 3:", int((r[:, 1] < 3).sum()), "std < 8:", int((r[:, 1] < 8).sum()))
    for nm, u in (("range 0", r[:, 0] == 0), ("range <= 8", r[:, 0] <= 8), ("range <= 24", r[:, 0] <= 24), ("std < 8", r[:, 1] < 8)):
        c = np.cumsum(u); print("   ", nm, "| y_img: measured shift / uniform rows above:", " ".join(f"{int(b)}: {int(b - a)}/{int(c[min(len(c) - 1, int(b))])}" for a, b in t[["y_ann", "y_img"]].values[:: max(1, len(t) // 6)]))
