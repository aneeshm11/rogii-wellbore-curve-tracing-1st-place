"""Are the strands of an annotated bundle told apart by ink colour?  For annotated bundle pairs (windows with >= 6
curves): mean ink colour under each strand in rows where the two are > 6 px apart; colour distance between the two
strands against the colour spread inside a strand."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, mt, store

def ink_at(img, xs, ys):
    H, W = img.shape[:2]
    x = np.clip(np.rint(xs).astype(int), 1, W - 2); y = np.clip(ys.astype(int), 0, H - 1)
    patch = np.stack([img[y, x + dx] for dx in (-1, 0, 1)], 1).astype(np.float32)        # (n, 3, 3)
    j = patch.min(2).argmin(1)
    px = patch[np.arange(len(x)), j] / 255.0
    return px, patch.min(2).min(1) < 200

def one(wid):
    try:
        ann = data.Ann(wid); zone = np.asarray(ann.zone, float)
        st = store.open_store(wid); out = []
        wins = [int(ya) for ya, zc in mt.windows(zone)]
        rng = np.random.default_rng(0); wins = [wins[i] for i in rng.permutation(len(wins))[:6]]
        for ya in wins:
            lohi, z, ids = ann.crop(ya, ya + 1600, 0, st.W, min_rows=4)
            K = len(lohi)
            if K < 6: continue
            img = st.crop(ya, min(st.H, ya + 1600), 0, st.W)
            lo = lohi[:, :, 0]; hi = lohi[:, :, 1]; pres = hi >= lo; c = (lo + hi) / 2
            cols = {}
            for i in range(K):
                rr = np.flatnonzero(pres[i] & (np.arange(lo.shape[1]) < img.shape[0]))
                if len(rr) < 100: continue
                px, ink = ink_at(img, c[i, rr], rr)
                if ink.sum() < 50: continue
                cols[i] = (rr, px, ink)
            keys = sorted(cols)
            for a_ in range(len(keys)):
                for b_ in range(a_ + 1, len(keys)):
                    i, j = keys[a_], keys[b_]
                    both = pres[i] & pres[j]
                    if both.sum() < 200: continue
                    gap = np.maximum(0, np.maximum(lo[i] - hi[j], lo[j] - hi[i]))
                    if (gap[both] <= 4).mean() < 0.3: continue
                    ap = both & (gap > 6)
                    if ap.sum() < 60: continue
                    def mcol(k):
                        rr, px, ink = cols[k]; m = ap[rr] & ink
                        return (px[m].mean(0), px[m].std(0).mean(), int(m.sum())) if m.sum() >= 30 else None
                    ci, cj = mcol(i), mcol(j)
                    if ci is None or cj is None: continue
                    out.append((wid, ya, K, float(np.abs(ci[0] - cj[0]).max()), float((ci[1] + cj[1]) / 2), float(max(ci[0].max() - ci[0].min(), cj[0].max() - cj[0].min()))))
        st.close()
        return out
    except Exception as e:
        return [(wid, -1, 0, 0.0, 0.0, repr(e)[:80])]

if __name__ == "__main__":
    w = data.wells_table(); ids = w[(w.part == "b12") & (w["mode"].isin(["rgb", "rgba", "pal"]))].id.tolist()
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr], columns=["id", "ya", "K", "cdist", "cstd", "sat"])
    err = d[d.ya < 0]; d = d[d.ya >= 0].copy(); d["sat"] = d.sat.astype(float)
    print(f"errors {len(err)} | bundle pairs with >= 60 rows apart: {len(d)} in {d.id.nunique()} wells | {time.time() - t0:.0f}s")
    print("colour distance between the two strands (max channel difference of mean ink colour, 0..1): quantiles 10/25/50/75/90 =", np.round(np.quantile(d.cdist, [0.1, 0.25, 0.5, 0.75, 0.9]), 3))
    print("colour spread inside a strand (mean channel std): median", round(float(d.cstd.median()), 3))
    for thr in (0.1, 0.2, 0.3):
        print(f"  pairs with colour distance > {thr}: {float((d.cdist > thr).mean()):.3f}")
    pw = d.groupby("id").cdist.apply(lambda s: float((s > 0.2).mean()))
    print("per well: share of its bundle pairs that are colour-distinct (> 0.2): quantiles 10/25/50/75/90 =", np.round(np.quantile(pw, [0.1, 0.25, 0.5, 0.75, 0.9]), 2), "| wells where >= 80 % of the pairs are colour-distinct:", int((pw >= 0.8).sum()), "of", len(pw))
