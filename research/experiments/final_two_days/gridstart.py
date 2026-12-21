"""row where the vertical frame lines of the log body begin (0 = normal crop) and end;   gridstart.py -> gridstart.parquet"""
import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
from lib import store, data
def one(a):
    w, H, W, src = a
    try:
        st = store.open_store(w); top = st.rows(0, min(H, 3000)).min(2); b0 = min(max(0, H // 3), max(0, H - 2200)); body = [st.rows(int(y), int(min(H, y + 1000))).min(2) for y in np.linspace(min(3000, H // 3), max(0, H - 4000), 4)]; bot = st.rows(max(0, H - 3000), H).min(2); st.close()
    except Exception as e: return w, src, W, H, 0, -1, -1, -1., -1.
    fr = np.array([(b < 150).mean(0) for b in body]); v = np.flatnonzero(np.median(fr, 0) >= .93)                                  # columns dark in almost every row of the body
    if len(v) == 0: v = np.flatnonzero(np.median(fr, 0) >= .80)
    if len(v) == 0: return w, src, W, H, 0, -1, -1, -1., -1.
    f = (top[:, v] < 150).mean(1); ok = f >= .7; n = 24; c = np.convolve(ok, np.ones(n), "valid") / n; i = np.flatnonzero(c >= .9); gs = int(i[0]) if len(i) else 3000
    while gs > 0 and ok[gs - 1]: gs -= 1
    f2 = (bot[:, v] < 150).mean(1)[::-1]; ok2 = f2 >= .7; c = np.convolve(ok2, np.ones(n), "valid") / n; i = np.flatnonzero(c >= .9); ge = int(i[0]) if len(i) else 3000
    return w, src, W, H, len(v), gs, ge, float(f[:max(1, gs)].mean()) if gs > 0 else 1., float(((top[:max(1, gs)] < 150).mean())) if gs > 0 else 0.
if __name__ == "__main__":
    a = data.wells_table(); b = data.test_table(); J = [(x.id, int(x.H), int(x.W), "train") for x in a.itertuples()] + [(x.id, int(x.H), int(x.W), "test") for x in b.itertuples()]
    with get_context("fork").Pool(9) as pool: r = pool.map(one, J, chunksize=16)
    pd.DataFrame(r, columns=["id", "src", "W", "H", "nv", "gs", "ge", "fv", "inktop"]).to_parquet("/workspace/scratch/fx/gridstart.parquet"); print(len(r), "scans")
