"""Unbiased estimate of annotator agreement: find training scans that are the SAME IMAGE (same width, mode, height within
3 rows, pixel content equal in sampled bands) without looking at the annotation, then score one annotation against the
other with the official metric."""
import sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, imio, mt, store
W = data.wells_table()
cand = []
for (wd, mo), g in W.groupby(["W", "mode"]):
    g = g.sort_values("H"); ids = g.id.values; H = g.H.values
    for i in range(len(g)):
        j = i + 1
        while j < len(g) and H[j] - H[i] <= 3:
            cand.append((ids[i], ids[j])); j += 1
print("candidate pairs (same width, mode, height within 3 rows):", len(cand), flush=True)

def bands(wid):
    st = store.open_store(wid); H, Wd = st.H, st.W; out = []
    for f in (0.1, 0.3, 0.5, 0.7, 0.9):
        y = int(f * (H - 200)); out.append(st.crop(y, y + 128, 0, Wd).astype(np.int16).sum(2))
    st.close(); return out

def same(a):
    ia, ib = a
    try:
        A, B = bands(ia), bands(ib)
    except Exception as e:
        return (ia, ib, -1.0, -1.0)
    d = [float(np.mean(np.abs(x - y) > 24)) for x, y in zip(A, B) if x.shape == y.shape]
    return (ia, ib, float(np.mean(d)) if d else -1.0, float(np.max(d)) if d else -1.0)

if __name__ == "__main__":
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(same, cand, chunksize=8)
    R = pd.DataFrame(res, columns=["a", "b", "diff_mean", "diff_max"])
    print("pairs compared:", len(R), "| identical bands (mean share of differing pixels < 0.5 %):", int(((R.diff_mean >= 0) & (R.diff_mean < 0.005)).sum()),
          "| < 2 %:", int(((R.diff_mean >= 0) & (R.diff_mean < 0.02)).sum()), f"| {time.time() - t0:.0f}s", flush=True)
    D = R[(R.diff_mean >= 0) & (R.diff_mean < 0.02)].copy(); rows = []
    part = W.set_index("id").part
    for r in D.itertuples():
        ca, za = imio.load_ann(r.a); cb, zb = imio.load_ann(r.b)
        try:
            s_ab = mt.well_score(cb, ca, zb); s_ba = mt.well_score(ca, cb, za)
        except Exception as e:
            s_ab = s_ba = np.nan
        rows.append(dict(a=r.a, b=r.b, pa=part[r.a], pb=part[r.b], diff=r.diff_mean, na=len(ca), nb=len(cb), nza=len(za), nzb=len(zb), mode=W.set_index("id").loc[r.a, "mode"],
                         W=int(W.set_index("id").loc[r.a, "W"]), H=int(W.set_index("id").loc[r.a, "H"]), a_on_b=s_ab, b_on_a=s_ba))
    D = pd.DataFrame(rows); D.to_parquet("/workspace/scratch/lift/dup_img.parquet")
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(D.sort_values("a_on_b").round(3).to_string())
    v = pd.concat([D.a_on_b, D.b_on_a]).dropna()
    if len(v):
        print(f"\nSAME IMAGE, two annotations: {len(D)} pairs | mean score of one annotation against the other {v.mean():.4f} | median {v.median():.4f} | >= 0.95: {(v >= 0.95).mean():.2f} | < 0.80: {(v < 0.8).mean():.2f} | < 0.5: {(v < 0.5).mean():.2f}")
        print("same number of annotated curves:", int((D.na == D.nb).sum()), "of", len(D), "| same number of zone rectangles:", int((D.nza == D.nzb).sum()))
