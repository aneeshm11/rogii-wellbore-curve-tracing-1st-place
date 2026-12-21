"""how annotators treat wrap-arounds: per labelled well and curve the sideways jumps > 200 px within 8 rows that are DRAWN (a segment of one piece) and those left OPEN (end of a piece -> start of another piece of the same curve, or of another curve)"""
import os, sys, numpy as np, pandas as pd, importlib.util
from multiprocessing import get_context
sp = importlib.util.spec_from_file_location("official_metric", "/workspace/rogii/data/metric.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
def one(a):
    wid, cv, part = a; C = M._parse_curves(cv, ValueError, "gt"); dr = op = oc = 0; Ld = 0.0; tot = 0.0; ends, starts = [], []; nc = len(C)
    for ci, c in enumerate(C):
        ps = []
        for piece in c:
            q = np.asarray(piece, float)
            if len(q) < 2: continue
            d = np.abs(np.diff(q, axis=0)); m = (d[:, 0] > 200) & (d[:, 1] <= 8); dr += int(m.sum()); Ld += float(d[m, 0].sum()); tot += float(np.hypot(d[:, 0], d[:, 1]).sum()); ps.append((q[0], q[-1]) if q[0, 1] <= q[-1, 1] else (q[-1], q[0]))
        ps.sort(key=lambda t: t[0][1])
        for (s0, e0), (s1, e1) in zip(ps[:-1], ps[1:]):
            if abs(s1[1] - e0[1]) <= 8 and abs(s1[0] - e0[0]) > 200: op += 1
        for s_, e_ in ps: starts.append((s_[0], s_[1], ci)); ends.append((e_[0], e_[1], ci))
    if len(ends) < 4000 and nc > 1:
        S = np.array(starts); E = np.array(ends); o = np.argsort(S[:, 1]); S = S[o]
        for x, y, ci in E: i, j = np.searchsorted(S[:, 1], [y - 8, y + 8]); t = S[i:j]; oc += int(((np.abs(t[:, 0] - x) > 200) & (t[:, 2] != ci)).any())
    return wid, part, nc, dr, op, oc, Ld, tot
if __name__ == "__main__":
    J = []
    for p in os.environ["PARTS"].split(","):
        for r in pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}).itertuples(): J.append((r.id, r.curves, p))
    with get_context("fork").Pool(9) as pool: r = pool.map(one, J, chunksize=4)
    pd.DataFrame(r, columns=["id", "part", "nc", "drawn", "open", "open_other", "ldrawn", "ltot"]).to_parquet(f"/workspace/scratch/fx/wraps_{os.environ['PARTS'].replace(',', '_')}.parquet"); print(len(J), "wells")
