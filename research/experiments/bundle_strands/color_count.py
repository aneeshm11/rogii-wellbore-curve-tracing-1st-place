"""Premise test: does the number of distinct INK COLOURS inside a tight ribbon tell how many curves are annotated there?
Held-out wells (rgb / rgba / palette). Tight group = annotated curves whose median distance over common rows is <= 6 px
(singletons included as groups of 1). Ink colours in the group's region (positions +- 3 px): hue bins for saturated ink
(12 bins) + one bin for dark neutral ink; a bin counts if it holds >= 6 % of the region's ink pixels."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, mt, store
NWIN = 8

def hue_bins(px):                                     # px (n, 3) uint8 -> bin id (0..11 hue, 12 dark neutral, -1 not ink)
    p = px.astype(np.float32) / 255.0; mx = p.max(1); mn = p.min(1); sat = (mx - mn) / np.maximum(mx, 1e-6)
    out = np.full(len(p), -1, np.int16)
    dark = (mx < 0.45) & (sat < 0.35); out[dark] = 12
    col = (sat >= 0.35) & (mn < 0.75)
    r, g, b = p[:, 0], p[:, 1], p[:, 2]; d = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6.0
    out[col] = np.floor(h[col] * 12).astype(np.int16) % 12
    return out

def one(wid):
    out = []
    try:
        ann = data.Ann(wid); zone = np.asarray(ann.zone, float); st = store.open_store(wid)
        wins = [int(ya) for ya, zc in mt.windows(zone)]; rng = np.random.default_rng(2)
        for wi in rng.permutation(len(wins))[:NWIN]:
            ya = wins[wi]
            lohi, z, ids = ann.crop(ya, ya + 1600, 0, st.W, min_rows=50)
            K = len(lohi)
            if K == 0: continue
            img = st.crop(ya, min(st.H, ya + 1600), 0, st.W); H, Wd = img.shape[:2]
            lo = lohi[:, :H, 0].astype(np.float32); hi = lohi[:, :H, 1].astype(np.float32); pres = hi >= lo; c = (lo + hi) / 2
            lab = np.arange(K)
            for i in range(K):
                for j in range(i + 1, K):
                    both = pres[i] & pres[j]
                    if both.sum() >= 200 and np.median(np.abs(c[i, both] - c[j, both])) <= 6:
                        a, b = lab[i], lab[j]; lab[lab == b] = a
            for g in np.unique(lab):
                mem = np.flatnonzero(lab == g); anyp = pres[mem].any(0); rows = np.flatnonzero(anyp)
                if len(rows) < 200: continue
                L = np.floor(np.where(pres[mem], lo[mem], 1e9).min(0) - 3).astype(int); R = np.ceil(np.where(pres[mem], hi[mem], -1e9).max(0) + 3).astype(int)
                px = np.concatenate([img[r, max(0, L[r]):min(Wd, R[r] + 1)] for r in rows[::2]])
                hb = hue_bins(px); ink = hb >= 0
                if ink.sum() < 100: continue
                cnt = np.bincount(hb[ink], minlength=13); share = cnt / cnt.sum()
                # other annotated curves crossing the region are not excluded; unannotated ink is the point of the test
                out.append(dict(id=wid, ya=ya, k=len(mem), ncol6=int((share >= 0.06).sum()), ncol12=int((share >= 0.12).sum()), ncol3=int((share >= 0.03).sum()), top=float(share.max()), dark=float(share[12]),
                                width=float(np.median((R - L)[rows])), rows=len(rows)))
        st.close()
    except Exception as e:
        out.append(dict(id=wid, ya=-1, err=repr(e)[:160]))
    return out

if __name__ == "__main__":
    w = data.wells_table(); ids = w[(w.part == "b12") & (w["mode"].isin(["rgb", "rgba", "pal"]))].id.tolist(); t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, ids, chunksize=2)
    d = pd.DataFrame([r for rr in res for r in rr]); d.to_parquet("/workspace/scratch/bundle/color_count.parquet")
    if "err" in d.columns: print("errors:", int(d.err.notna().sum()), d.err.dropna().head(2).tolist()); d = d[d.ya >= 0]
    print(f"{d.id.nunique()} wells, {len(d)} groups | {time.time() - t0:.0f}s")
    d["kc"] = d.k.clip(upper=6)
    for c in ("ncol6", "ncol12"):
        print(f"\nannotated curves in the tight group (rows) against distinct ink colours ({c}, columns):")
        print(pd.crosstab(d.kc, d[c].clip(upper=7)).to_string())
        print(f"  colours == curves: {(d[c] == d.k).mean():.3f} | within 1: {((d[c] - d.k).abs() <= 1).mean():.3f} | for groups of >= 2 curves: exact {(d[c] == d.k)[d.k >= 2].mean():.3f}, colours >= curves {(d[c] >= d.k)[d.k >= 2].mean():.3f} | for single curves: one colour {(d[c] == 1)[d.k == 1].mean():.3f}")
    print("\ncorrelation of the colour count with the number of annotated curves: ", round(float(np.corrcoef(d.k, d.ncol6)[0, 1]), 3))
