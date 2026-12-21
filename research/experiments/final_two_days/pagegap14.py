"""page structure of every scan: runs of rows without ink over the whole width (page gaps), their spacing;  header remains at the top.   pagegap.py -> pagegap.parquet (one row per scan) + pagegap14_runs.pkl"""
import sys, pickle; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
from lib import store, data
def one(a):
    w, H, W, src = a
    try:
        st = store.open_store(w); k = []; d = []
        for y in range(0, min(H, 14000), 7000): im = st.rows(y, min(H, y + 7000)); g = im.min(2); k.append((g < 200).sum(1).astype(np.int32)); d.append((g < 110).sum(1).astype(np.int32))
        st.close(); k = np.concatenate(k); d = np.concatenate(d)
    except Exception as e: return dict(id=w, src=src, err=repr(e)[:80]), None
    blank = k <= .004 * W; e = np.flatnonzero(np.diff(np.concatenate([[0], blank.astype(np.int8), [0]]))); s, t = e[::2], e[1::2]; L = t - s; m = L >= 6; s, t, L = s[m], t[m], L[m]; o = dict(id=w, src=src, W=W, H=H, nrun=len(s), blank=int(L.sum()), lmax=int(L.max()) if len(L) else 0); best = (0, 0, 0.)
    if len(s) >= 3:                                              # regular spacing: the period P for which most runs have a partner one period further
        for lo in (6, 12):
            q = s[L >= lo]
            if len(q) < 3: continue
            for P in np.unique(np.round(np.concatenate([np.diff(q), q[2:] - q[:-2], q[3:] - q[:-3] if len(q) > 3 else []])).astype(int)):
                if P < 400 or P > 5000: continue
                j = np.searchsorted(q, q + P); hit = np.minimum(np.abs(q[np.clip(j, 0, len(q) - 1)] - q - P), np.abs(q[np.clip(j - 1, 0, len(q) - 1)] - q - P)) <= 6; n = int(hit.sum()); need = (min(H, 14000) - P) / P; sc = n / max(1., need)
                if sc > best[2] + .02 or (abs(sc - best[2]) <= .02 and n > best[0]): best = (n, int(P), float(sc))
    o.update(phit=best[0], P=best[1], pshare=best[2]); return o, (s.astype(np.int32), t.astype(np.int32))
if __name__ == "__main__":
    a = data.wells_table(); b = data.test_table(); J = [(x.id, int(x.H), int(x.W), "train") for x in a.itertuples()] + [(x.id, int(x.H), int(x.W), "test") for x in b.itertuples()]
    with get_context("fork").Pool(9) as pool: r = pool.map(one, J, chunksize=8)
    d = pd.DataFrame([x[0] for x in r]); d.to_parquet("/workspace/scratch/fx/pagegap14.parquet"); pickle.dump({x[0]["id"]: x[1] for x in r}, open("/workspace/scratch/fx/pagegap14_runs.pkl", "wb")); print(len(d), "scans | regular blank runs (share >= .6):", d[d.pshare >= .6].groupby("src").size().to_dict()); print(d[d.pshare >= .6].P.value_counts().head(20).to_dict())
