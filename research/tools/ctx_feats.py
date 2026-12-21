"""CPU: score the candidates of a reference dump with a second, half-resolution view of the same wells.
  bash cpu.sh 8 tools/ctx_feats.py <ref_dump_dir> <half_res_dump_dir> <out.parquet> [shrink=2]
For every reference candidate (id, ya, k): the half-resolution candidate that overlaps it best (row intervals on the
half-resolution grid, 1 cell = 4 px of tolerance) -> ctx_p (its class score, 0 if none with F >= 0.5), ctx_f, ctx_q."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import infer
REF, CTX, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
S = int(sys.argv[4]) if len(sys.argv) > 4 else 2


def down(lo, hi, s):
    """(n, R) intervals on the reference grid -> (n, ceil(R / s)) on the grid of the small view (rows pooled, cells // s)."""
    n, R = lo.shape; Rs = (R + s - 1) // s
    L = np.full((n, Rs * s), -1, np.int32); H = np.full((n, Rs * s), -1, np.int32); L[:, :R] = lo; H[:, :R] = hi
    L = L.reshape(n, Rs, s); H = H.reshape(n, Rs, s); pres = L >= 0
    lo2 = np.where(pres, L, 10**6).min(2) // s; hi2 = np.where(pres, H, -1).max(2) // s
    any_ = pres.any(2)
    return np.where(any_, lo2, -1), np.where(any_, hi2, -1)


def one(wid):
    try:
        ref = infer.load_dump(f"{REF}/{wid}.npz"); p = f"{CTX}/{wid}.npz"
        ctx = {w["ya"]: w for w in infer.load_dump(p)} if os.path.exists(p) else {}
        rows = []
        for w in ref:
            n = len(w["prob"])
            if n == 0: continue
            c = ctx.get(w["ya"] // S)
            f = np.zeros(n); cp = np.zeros(n); cq = np.zeros(n); nn = 0
            if c is not None and len(c["prob"]):
                rl, rh = down(w["lo"].astype(np.int32), w["hi"].astype(np.int32), S)
                cl, ch = c["lo"].astype(np.int32), c["hi"].astype(np.int32)
                R = min(rl.shape[1], cl.shape[1]); rl, rh, cl, ch = rl[:, :R], rh[:, :R], cl[:, :R], ch[:, :R]
                pr = rl >= 0; pc = cl >= 0
                both = pr[:, None, :] & pc[None, :, :]
                ov = both & (rl[:, None, :] - 1 <= ch[None, :, :]) & (cl[None, :, :] - 1 <= rh[:, None, :])
                o = ov.sum(2).astype(np.float64)
                P = o / np.maximum(pc.sum(1)[None, :], 1); Rc = o / np.maximum(pr.sum(1)[:, None], 1)
                Fm = 2 * P * Rc / np.maximum(P + Rc, 1e-9)
                j = Fm.argmax(1); f = Fm[np.arange(n), j]; ok = f >= 0.5
                cp = np.where(ok, c["prob"][j], 0.0); cq = np.where(ok, c["qual"][j], 0.0); nn = len(c["prob"])
            for k in range(n):
                rows.append((wid, int(w["ya"]), k, float(cp[k]), float(f[k]), float(cq[k]), nn))
        return rows, None
    except Exception:
        import traceback
        return [], wid + ": " + traceback.format_exc()[-500:]


if __name__ == "__main__":
    t0 = time.time()
    ids = sorted(f[:-4] for f in os.listdir(REF) if f.endswith(".npz") and ".part" not in f)
    if len(sys.argv) > 5: ids = [i for i in ids if os.path.exists(f"{CTX}/{i}.npz")]
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    bad = [e for _, e in res if e]
    if bad: print("ERRORS", len(bad), bad[0])
    d = pd.DataFrame([r for rr, _ in res for r in rr], columns=["id", "ya", "k", "ctx_p", "ctx_f", "ctx_q", "ctx_n"]); d.to_parquet(OUT)
    print(f"{len(ids)} wells, {len(d)} reference candidates | matched by the small view (F >= 0.5): {(d.ctx_f >= 0.5).mean():.3f} | of those with reference score >= 0.5: see CV | {time.time() - t0:.0f}s")
