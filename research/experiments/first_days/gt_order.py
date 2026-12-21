"""Do the annotated strands of a bundle keep their left-to-right order along depth?  Per pair of annotated curves that
travel together in a window (within 4 px of each other in >= 30 % of their common rows, >= 200 common rows):
share of the rows where they are clearly apart (> 4 px) in which their order is the opposite of the pair's majority order."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, mt, imio

def one(wid):
    try:
        ann = data.Ann(wid)
        zone = np.asarray(ann.zone, float)
        out = []
        for ya, zc in mt.windows(zone):
            ya = int(ya)
            lohi, z, ids = ann.crop(ya, ya + 1600, 0, 100000, min_rows=4)
            K = len(lohi)
            if K < 2: continue
            lo = lohi[:, :, 0]; hi = lohi[:, :, 1]; pres = hi >= lo
            c = np.where(pres, (lo + hi) / 2, np.nan)
            for i in range(K):
                for j in range(i + 1, K):
                    both = pres[i] & pres[j]
                    nb = int(both.sum())
                    if nb < 200: continue
                    gap = np.maximum(0, np.maximum(lo[i] - hi[j], lo[j] - hi[i]))[both]
                    near = float((gap <= 4).mean())
                    if near < 0.3: continue
                    dd = (c[i] - c[j])[both]; apart = gap > 4
                    if apart.sum() < 10:
                        out.append((wid, ya, K, nb, near, 0, 0.0)); continue
                    s = np.sign(dd[apart]); maj = 1.0 if (s > 0).sum() >= (s < 0).sum() else -1.0
                    out.append((wid, ya, K, nb, near, int(apart.sum()), float((s == -maj).mean())))
        return out
    except Exception as e:
        return [(wid, -1, 0, 0, 0.0, 0, repr(e)[:100])]

if __name__ == "__main__":
    w = data.wells_table(); ids = w[w.part == "b12"].id.tolist()
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=4)
    d = pd.DataFrame([r for rr in res for r in rr], columns=["id", "ya", "K", "common", "near", "apart", "minority"])
    err = d[d.ya < 0]; d = d[d.ya >= 0].copy(); d["minority"] = d.minority.astype(float)
    print(f"errors {len(err)} | bundle pairs (window level) {len(d)} in {d.id.nunique()} wells | {time.time() - t0:.0f}s")
    a = d[d.apart >= 10]
    print(f"pairs that are clearly apart in >= 10 rows: {len(a)} | rows apart per pair: median {a.apart.median():.0f} | minority-order share: mean {a.minority.mean():.3f}, weighted by rows apart {np.average(a.minority, weights=a.apart):.3f}")
    print("  share of such pairs with minority order below 5 pct: %.3f | below 20 pct: %.3f | above 40 pct (order flips freely): %.3f" % ((a.minority < 0.05).mean(), (a.minority < 0.2).mean(), (a.minority > 0.4).mean()))
    for lo_, hi_ in ((2, 5), (6, 8), (9, 100)):
        q = a[(a.K >= lo_) & (a.K <= hi_)]
        if len(q): print(f"  windows with {lo_}-{hi_} curves: pairs {len(q)} | minority-order share (row weighted) {np.average(q.minority, weights=q.apart):.3f} | pairs below 5 pct minority {(q.minority < 0.05).mean():.3f}")
