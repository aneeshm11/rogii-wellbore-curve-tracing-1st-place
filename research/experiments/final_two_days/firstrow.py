"""first and last row covered by the kept curves of every well of a frame.   firstrow.py <out>   env as the frame (V.KM / windows)"""
import sys, os; OUT = sys.argv[1]; TEST = os.environ.get("FR_TEST"); sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
if TEST: import alt_var, build_test as B; V = B.V
else: import fastscore as FS; V = FS.V
def one(wid):
    a, b, n, r0 = 10 ** 9, -1, 0, []
    for w in V.L.windows_of(wid, V.KM[wid]):
        for k in np.flatnonzero(w["prob"] >= .35):
            r = np.flatnonzero(w["lo"][k] >= 0)
            if len(r) < 20: continue
            a = min(a, int(w["ya"] + 2 * r[0])); b = max(b, int(w["ya"] + 2 * r[-1])); n += 1
            if w["ya"] < 1600: r0.append(int(w["ya"] + 2 * r[0]))
    return wid, a if n else -1, b, n, float(np.median(r0)) if r0 else -1.
if __name__ == "__main__":
    if not TEST: FS.prep()
    with get_context("fork").Pool(9) as pool: r = pool.map(one, sorted(V.KM), chunksize=4)
    pd.DataFrame(r, columns=["id", "p0", "p1", "n", "pmed"]).to_parquet(OUT); print(len(r), "wells")
