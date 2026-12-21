"""continuity of every fused candidate across the window borders:  feat.py <val|test> <out dir>   -> <wid>.npz: key (ya, k), X (COLS)"""
import sys, os; KIND, OUT = sys.argv[1:3]; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.argv = ["x"]
import numpy as np
from multiprocessing import get_context
if KIND == "test": sys.path.insert(0, "/workspace/scratch/diag/L1_metric"); import build_test as BT; V = BT.V
else: import variants_g1 as V
L = V.L; ED, TOL = 6, 14.0
COLS = ["f", "top", "bot", "pu", "pd", "pu2", "pd2", "cu", "cd", "cu_n", "cd_n", "first", "last", "rows", "n_kept", "nw", "fu", "fd", "gapu", "gapd"]
near = lambda p, q: max(0.0, max(p[0] - q[1], q[0] - p[1])) <= TOL
def one(wid):
    ws = sorted(L.windows_of(wid, V.KM[wid]), key=lambda w: int(w["ya"])); E = []
    for w in ws:
        e = {}
        for k in np.flatnonzero(w["prob"] >= .01):
            lo, hi = w["lo"][k].astype(float), w["hi"][k].astype(float); r = np.flatnonzero(lo >= 0)
            if len(r) < 6: continue
            a, b = r[0], r[-1]; e[int(k)] = (a, (2 * lo[a] + .5, 2 * hi[a] + 1.5), len(lo) - 1 - b, (2 * lo[b] + .5, 2 * hi[b] + 1.5), float(w["prob"][k]), len(r))
        E.append(e)
    n = len(ws); adj = [i + 1 < n and int(ws[i + 1]["ya"]) == int(ws[i]["ya"]) + 1600 for i in range(n)]; UP, DN = [{} for _ in range(n)], [{} for _ in range(n)]
    for i in range(n - 1):
        if not adj[i]: continue
        for k, e in E[i].items():
            if e[2] > ED: continue
            for kk, q in E[i + 1].items():
                if q[0] <= ED and near(e[3], q[1]): DN[i].setdefault(k, []).append((q[4], kk)); UP[i + 1].setdefault(kk, []).append((e[4], k))
    def walk(i, k, D, s):
        ps = []; 
        for _ in range(6):
            c = D[i].get(k)
            if not c: break
            p, k = max(c); i += s; ps.append(p)
        return ps
    key, X = [], []
    for i in range(n):
        kept = sum(e[4] >= .35 for e in E[i].values())
        for k, e in E[i].items():
            u, d = sorted(UP[i].get(k, []), reverse=True), sorted(DN[i].get(k, []), reverse=True); wu, wd = walk(i, k, UP, -1), walk(i, k, DN, 1); first, last = float(i == 0 or not adj[i - 1]), float(i == n - 1 or not adj[i])
            X.append([e[4], float(e[0] <= ED), float(e[2] <= ED), u[0][0] if u else -1., d[0][0] if d else -1., u[1][0] if len(u) > 1 else -1., d[1][0] if len(d) > 1 else -1., np.mean(wu) if wu else -1., np.mean(wd) if wd else -1., len(wu), len(wd), first, last, e[5] / 800., kept, n, sum(p for p, _ in u), sum(p for p, _ in d), e[0] / 800., e[2] / 800.]); key.append((int(ws[i]["ya"]), k))
    if key: np.savez(f"{OUT}/{wid}.npz", key=np.array(key, np.int64), X=np.array(X, np.float32))
    return len(key)
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with get_context("fork").Pool(9) as pool: r = pool.map(one, sorted(V.KM), chunksize=2)
    print(KIND, len(r), "wells", sum(r), "candidates")
