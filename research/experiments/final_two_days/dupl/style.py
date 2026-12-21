"""style census of the sector bundle:  for every annotated curve of the track the ink under its path on rows where every other curve is > ISO px away; and the exact-duplicate pairs.  style.py <wid> ..."""
import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd, importlib.util
from multiprocessing import get_context
from lib import store
sp = importlib.util.spec_from_file_location("official_metric", "/workspace/rogii/data/metric.py"); M = importlib.util.module_from_spec(sp); sp.loader.exec_module(M)
W_ = pd.read_parquet("/workspace/scratch/fx/dupl/wells.parquet"); ISO = 4
def paths(wid):
    p = W_.loc[wid, "part"]; d = pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}).set_index("id").loc[wid]; C = M._parse_curves(d.curves, ValueError, "gt"); z = np.asarray(M._parse_zone(d.zone), float); Y = np.arange(int(z[:, 1].min()), int(z[:, 3].max())); X = []
    for c in C:
        x = np.full(len(Y), np.nan)
        for piece in c:
            q = np.asarray(piece, float)
            if len(q) < 2: continue
            o = np.argsort(q[:, 1], kind="stable"); m = (Y >= q[:, 1].min()) & (Y <= q[:, 1].max()); x[m] = np.interp(Y[m], q[o, 1], q[o, 0])
        X.append(x)
    cz = [a for a in z if 740 <= a[0] <= 800 and 1080 <= a[2] <= 1130]; a0, a1 = (cz[0][0], cz[0][2]) if cz else (760, 1110)
    return Y, np.array([x for x in X if a0 <= np.nanmedian(x) <= a1])
NAMES = ["white", "grey", "black", "red", "green", "blue", "yellow", "cyan", "magenta", "other"]
def cls(rgb):
    r, g, b = [rgb[..., i].astype(int) for i in range(3)]; mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b); out = np.full(r.shape, 9); sat = mx - mn
    out[(sat < 40) & (mn >= 200)] = 0; out[(sat < 40) & (mn < 200) & (mx >= 90)] = 1; out[(sat < 40) & (mx < 90)] = 2; H, L = 150, 130
    c = sat >= 40; out[c & (r >= H) & (g < L) & (b < L)] = 3; out[c & (g >= H) & (r < L) & (b < L)] = 4; out[c & (b >= H) & (r < L) & (g < L)] = 5; out[c & (r >= H) & (g >= H) & (b < L)] = 6; out[c & (g >= H) & (b >= H) & (r < H)] = 7; out[c & (r >= H) & (b >= H) & (g < H)] = 8; return out
def one(wid):
    Y, X = paths(wid); st = store.open_store(wid); n = len(X); lines = []; F = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ok = np.isfinite(X[i]) & np.isfinite(X[j]); F[i, j] = (np.abs(X[i] - X[j])[ok] <= 1.0).mean() if ok.sum() > 800 else 0
    dup = [(i, j, round(F[i, j], 3)) for i in range(n) for j in range(i + 1, n) if F[i, j] > .9]
    cnt = np.zeros((n, 10), int); A = np.zeros(n, int)
    for y0 in range(0, len(Y), 4000):
        s = slice(y0, min(len(Y), y0 + 4000)); im = cls(st.rows(int(Y[s.start]), int(Y[s.stop - 1]) + 1)[:, :, :3]); xs = X[:, s]
        for i in range(n):
            o = np.ones(xs.shape[1], bool) & np.isfinite(xs[i])
            for j in range(n):
                if j != i and not any({i, j} == {a, b} for a, b, _ in dup): o &= ~(np.abs(xs[j] - xs[i]) <= ISO)
            r = np.flatnonzero(o); A[i] += len(r)
            if len(r) == 0: continue
            xx = np.rint(xs[i, r]).astype(int); best = np.zeros(len(r), int)
            for dx in (1, -1, 0):
                v = im[np.minimum(r, im.shape[0] - 1), np.clip(xx + dx, 0, im.shape[1] - 1)]; best = np.where(v >= 2, v, np.where(best >= 2, best, np.maximum(best, v)))
            cnt[i] += np.bincount(best, minlength=10)
    st.close(); L = [f"{wid}: {n} annotated pieces | exact pairs {dup}"]
    for i in np.argsort(-A):
        if A[i] < 30: L.append(f"   curve {i}: alone in {A[i]} rows"); continue
        s = cnt[i] / A[i]; L.append(f"   curve {i}: alone in {A[i]} rows: " + " ".join(f"{NAMES[k]} {s[k]:.2f}" for k in np.argsort(-s) if s[k] >= .06))
    return "\n".join(L)
if __name__ == "__main__":
    with get_context("fork").Pool(8) as pool:
        for r in pool.imap(one, sys.argv[1:]): print(r, flush=True)
