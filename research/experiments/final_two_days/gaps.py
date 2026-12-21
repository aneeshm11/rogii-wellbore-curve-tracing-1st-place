"""blank rows (no ink over the whole width) of a scan: runs, their positions, cumulative count against the measured shift of the annotation.   gaps.py"""
import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from lib import store
X = "/workspace/scratch/fx"; S = pd.read_parquet(f"{X}/shiftloc_zero.parquet")
def prof(w):
    st = store.open_store(w); H, W, C = st.shape; k = []
    for y in range(0, H, 8192): im = st.rows(y, min(H, y + 8192)); k.append((im.min(2) < 200).sum(1))
    st.close(); return np.concatenate(k), H, W
for w in ("c91e830b", "ecc2e478", "eb1f7b73", "c8d21582", "e5bfc8f4", "cd9bafc5", "e6bbf786", "e275d9fb", "caf80d19", "dfb7b514"):
    k, H, W = prof(w); blank = k <= 0.004 * W; e = np.flatnonzero(np.diff(np.concatenate([[0], blank.astype(np.int8), [0]]))); a, b = e[::2], e[1::2]; L = b - a; big = L >= 12; c = np.cumsum(blank); cb = np.zeros(H, int)
    for s, t in zip(a[big], b[big]): cb[s:t] = 1
    cb = np.cumsum(cb); d = np.diff((a[big] + b[big]) / 2); t = S[(S.id == w) & (S.match >= .45) & (S.match >= 1.2 * S.second)].sort_values("y")
    print(w, "H", H, "| blank runs >= 12 rows:", int(big.sum()), "lengths", np.unique(L[big], return_counts=True)[0][:10].tolist(), np.unique(L[big], return_counts=True)[1][:10].tolist(), "| spacing", np.round(np.quantile(d, [.1, .5, .9]), 1).tolist() if len(d) else "", "| total", int(cb[-1]))
    print("    y_ann: measured shift / blank rows above:", " ".join(f"{int(y)}: {int(dy)}/{int(cb[min(H - 1, int(y + 1500 + dy))])}" for y, dy in t[["y", "dy"]].values[:: max(1, len(t) // 9)]))
