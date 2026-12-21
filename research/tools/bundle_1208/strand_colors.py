"""Exact ink colour of every annotated curve in the windows of the ribbon table: pixels at the annotated centre +-1 px
on every annotated row, near-white dropped; modal RGB value, its share of the ink pixels and the runner-up.
  bash cpu.sh 8 strand_colors.py <ribbon table> <out.parquet>"""
import sys, os
sys.path.insert(0, '/workspace/rogii/work')
import numpy as np, pandas as pd
from multiprocessing import get_context
from lib import data, store
T = pd.read_parquet(sys.argv[1]); OUT = sys.argv[2]
def one(g):
    wid, q = g; out = []
    try:
        ann = data.Ann(wid)
        with store.open_store(wid) as st:
            Wd = st.W
            for ya in sorted(q.ya.unique()):
                ya = int(ya); img = st.crop(ya, ya + 1600, 0, Wd).astype(np.int32); code = img[..., 0] * 65536 + img[..., 1] * 256 + img[..., 2]; ink = img.min(-1) < 235
                lohi, z, ids = ann.crop(ya, ya + 1600, 0, Wd, min_rows=4)
                for j, k in enumerate(ids):
                    lo = lohi[j, :, 0]; hi = lohi[j, :, 1]; rr = np.flatnonzero(hi >= lo)
                    if len(rr) == 0: continue
                    c = np.clip(np.rint((lo[rr] + hi[rr]) / 2).astype(int), 1, Wd - 2)
                    cc = np.stack([code[rr, c - 1], code[rr, c], code[rr, c + 1]], 1); ii = np.stack([ink[rr, c - 1], ink[rr, c], ink[rr, c + 1]], 1)
                    v = cc[ii]
                    if len(v) < 20:
                        out.append(dict(id=wid, ya=ya, k=int(k), code=-1, share=0.0, code2=-1, share2=0.0, n_ink=int(len(v)), n_rows=int(len(rr)))); continue
                    u, n = np.unique(v, return_counts=True); o = np.argsort(-n)
                    out.append(dict(id=wid, ya=ya, k=int(k), code=int(u[o[0]]), share=float(n[o[0]] / n.sum()), code2=int(u[o[1]]) if len(u) > 1 else -1,
                                    share2=float(n[o[1]] / n.sum()) if len(u) > 1 else 0.0, n_ink=int(len(v)), n_rows=int(len(rr))))
    except Exception as e:
        out.append(dict(id=wid, ya=-1, k=-1, code=-1, share=0.0, code2=-1, share2=0.0, n_ink=0, n_rows=0))
    return out
if __name__ == '__main__':
    with get_context('fork').Pool(8) as pool:
        res = pool.map(one, list(T.groupby('id')), chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr]); nerr = int((d.ya < 0).sum()); d = d[d.ya >= 0].reset_index(drop=True); d.to_parquet(OUT)
    print(f"{len(d)} curve-windows in {d.id.nunique()} wells, {d.groupby(['id', 'ya']).ngroups} windows | errors {nerr} | modal colour share: quartiles {d.share.quantile([.1, .25, .5, .75]).round(2).tolist()} | share >= 0.45: {(d.share >= 0.45).mean():.3f} | >= 0.6: {(d.share >= 0.6).mean():.3f} | too little ink: {(d.code < 0).mean():.3f}")
