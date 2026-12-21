"""12-20: LOCAL repeated tracks: two neighbouring blocks [x0, x0+P) and [x0+P, x0+2P) with the same ink, anywhere in the scan.   localrep.py <test|train> -> local_<which>.parquet
5 bands of 1,024 rows, bit-packed ink (min channel < 150) without frame / grid columns; for every shift P and every position x0: share of the block's ink found again P px to the right (fwd) and back (bwd),
minus the share at wrong shifts (P +- 14 / 22 px), which grid rows and dense fills give as well."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from multiprocessing import get_context
from lib import store, data


def one(a):
    wid, H, W = a
    try:
        st = store.open_store(wid); bands = []
        for fr in (.15, .35, .5, .65, .85):
            y0 = int(max(0, min(H - 1024, fr * H - 512))) // 8 * 8; img = st.rows(y0, min(H, y0 + 1024)); bands.append((img.min(2) < 150)[: img.shape[0] // 64 * 64])
        st.close()
    except Exception as e: return dict(id=wid, W=W, err=repr(e)[:80])
    ink = np.concatenate(bands, 0); ink &= (ink.mean(0) < .6)[None, :]; ink &= (ink.mean(1) < .6)[:, None]
    if ink.sum() < 800 or W < 330: return dict(id=wid, W=W, P=0, x0=0, fwd=0., bwd=0., exc=0., n=int(ink.sum()))
    dil = ink | np.roll(ink, 1, 1) | np.roll(ink, -1, 1); A = np.packbits(ink, axis=0); B = np.packbits(dil, axis=0); k = A.shape[0] // 8 * 8; A = np.ascontiguousarray(A[:k].T).view(np.uint64); B = np.ascontiguousarray(B[:k].T).view(np.uint64)      # (W, words)
    cs = lambda v: np.concatenate([[0], np.cumsum(v)]); ca = cs(np.bitwise_count(A).sum(1)); Ps = np.arange(160, min(W // 2 + 12, 1300) + 1, 1); X0 = np.arange(0, W - 280, 8); F = np.full((len(Ps), len(X0)), np.nan, np.float32); R = F.copy(); N = np.zeros_like(F)
    for i, P in enumerate(Ps):
        f = cs(np.bitwise_count(A[: W - P] & B[P:]).sum(1)); r = cs(np.bitwise_count(B[: W - P] & A[P:]).sum(1)); ok = X0 + 2 * P <= W + 12; x = X0[ok]; e1 = np.minimum(x + P, W - P); e2 = np.minimum(x + 2 * P, W)
        n1 = ca[x + P] - ca[x]; n2 = ca[e2] - ca[x + P]; n = np.minimum(n1, n2); g = (n >= 350) & (np.maximum(n1, n2) <= .30 * P * ink.shape[0]); j = np.flatnonzero(ok)[g]; F[i, j] = (f[e1] - f[x])[g] / n1[g]; R[i, j] = (r[e1] - r[x])[g] / n2[g]; N[i, j] = n[g]
    m = np.fmin(F, R); bg = np.zeros_like(m)
    for d in (-40, -22, -14, 14, 22, 40): q = np.full_like(m, np.nan); s = slice(max(0, d), len(Ps) + min(0, d)); t = slice(max(0, -d), len(Ps) + min(0, -d)); q[t] = m[s]; bg = np.fmax(bg, np.nan_to_num(q))
    e = np.where(np.isfinite(m) & (Ps[:, None] >= 200), m - bg, -1); i, j = np.unravel_index(int(np.argmax(e)), e.shape); pf = np.where((m >= .975) & (e >= .05), N * np.ones_like(e), 0); a_, b_ = np.unravel_index(int(np.argmax(pf)), pf.shape); hit = pf[a_, b_] > 0; return dict(pP=int(Ps[a_]) if hit else 0, px0=int(X0[b_]) if hit else 0, pm=float(m[a_, b_]) if hit else 0., pexc=float(e[a_, b_]) if hit else 0., pn=int(N[a_, b_]) if hit else 0, id=wid, W=W, P=int(Ps[i]), x0=int(X0[j]), fwd=float(F[i, j]), bwd=float(R[i, j]), exc=float(e[i, j]), n=int(N[i, j]))


if __name__ == "__main__":
    which = sys.argv[1]; t = data.test_table() if which == "test" else data.wells_table(); jobs = [(r.id, int(r.H), int(r.W)) for r in t.itertuples()]
    with get_context("fork").Pool(9) as pool: T = pd.DataFrame(pool.map(one, jobs, chunksize=8))
    T.to_parquet(f"/workspace/scratch/dup/localp_{which}.parquet"); print(which, len(T), "errors", int(T["err"].notna().sum()) if "err" in T else 0, "| excess >= .3:", int((T.exc >= .3).sum()), ">= .4:", int((T.exc >= .4).sum()), ">= .5:", int((T.exc >= .5).sum()))
