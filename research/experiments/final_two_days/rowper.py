"""precise vertical period of the horizontal grid lines of a scan: row darkness profile over the whole height, spectrum peak refined.   rowper.py <ids file|all:<parts>|test> <out>"""
import sys, os; sys.path.insert(0, "/workspace/rogii/work"); A, OUT = sys.argv[1], sys.argv[2]
import numpy as np, pandas as pd
from multiprocessing import get_context
from lib import store, data
def one(a):
    w, H, W = a
    try:
        st = store.open_store(w); r = []
        for y in range(0, H, 8192): im = st.rows(y, min(H, y + 8192)); r.append((im.min(2) < 170).mean(1).astype(np.float32))
        st.close()
    except Exception as e: return w, H, W, 0., 0., 0., repr(e)[:60]
    p = np.concatenate(r); q = p - np.convolve(p, np.ones(41) / 41, "same"); q = np.clip(q, 0, None); q -= q.mean(); n = 1 << int(np.ceil(np.log2(4 * len(q)))); f = np.abs(np.fft.rfft(q, n)) ** 2; fr = np.arange(len(f)) / n; per = 1 / np.maximum(fr, 1e-9)
    best = []; s = np.zeros(len(f))                       # harmonic sum: lines with period T give peaks at k / T
    lo, hi = int(n / 420), int(n / 12); idx = np.arange(lo, hi)
    for k in (1, 2, 3, 4, 5): j = np.minimum(idx * k, len(f) - 1); s[idx] += np.log1p(np.maximum.reduce([f[np.clip(j + d, 0, len(f) - 1)] for d in (-1, 0, 1)]))
    i = int(idx[np.argmax(s[idx])]); T = per[i]; med = np.median(s[idx]); fs = f[lo:hi]; i2 = lo + int(np.argmax(fs)); return w, H, W, float(T), float(per[i2]), float(f[i2] / f[lo:hi].sum()), ""
if __name__ == "__main__":
    t = data.test_table() if A == "test" else data.wells_table()
    if A.startswith("all:"): t = t[t.part.isin(A[4:].split(","))]
    elif A != "test": s = set(open(A).read().split()); t = t[t.id.isin(s)]
    with get_context("fork").Pool(9) as pool: r = pool.map(one, [(x.id, int(x.H), int(x.W)) for x in t.itertuples()], chunksize=4)
    d = pd.DataFrame(r, columns=["id", "H", "W", "T", "T1", "pw", "err"]); d.to_parquet(OUT); print(len(d), "scans"); print(d.round(4).head(40).to_string() if len(d) < 60 else d.describe().round(3).to_string())
