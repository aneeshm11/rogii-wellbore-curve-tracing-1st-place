"""test scans that show the same log as a labelled scan: candidate pairs by size (equal width and height, or the same size ratio = another resolution), verified on the ink of 8 stripes with a free vertical shift"""
import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd, cv2
from multiprocessing import get_context
from lib import store, data
cv2.setNumThreads(1)
a = data.test_table()[["id", "W", "H"]]; b = data.wells_table()[["id", "W", "H", "part"]]; R = []
bw, bh = b.W.values.astype(float), b.H.values.astype(float)
for r in a.itertuples():
    q = (np.abs(bw - r.W) <= 12) & (np.abs(bh - r.H) <= 0.004 * r.H + 40)                                      # same resolution
    s = bw / r.W; t = bh / r.H; z = (np.abs(s / t - 1) <= .004) & ((np.abs(s - 2) < .06) | (np.abs(s - .5) < .02) | (np.abs(s - 1.333) < .02) | (np.abs(s - .75) < .02) | (np.abs(s - 1.5) < .02) | (np.abs(s - .667) < .01))
    for j in np.flatnonzero(q | z): R.append((r.id, int(r.W), int(r.H), b.id.values[j], int(bw[j]), int(bh[j]), b.part.values[j]))
def ink(w, y, n, scale, ow):
    st = store.open_store(w); H, W = st.shape[:2]; y0 = int(np.clip(y, 0, max(0, H - n))); im = st.rows(y0, min(H, y0 + n)).min(2); st.close(); k = (im < np.minimum(170, np.median(im) - 40)).astype(np.float32); k = k * (k.mean(0) < .5)[None]; k = k * (k.mean(1) < .5)[:, None]; return cv2.resize(k, (ow, max(1, int(round(k.shape[0] * scale)))), interpolation=cv2.INTER_AREA)
def one(p):
    t, W, H, l, W2, H2, part = p; ow = 425; res = []
    try:
        for f in (.12, .3, .5, .7, .88):
            s1 = ow / W; s2 = ow / W2; n1 = int(600 / s1); A = ink(t, f * H - n1 / 2, n1, s1, ow); n2 = int(760 / s2); B = ink(l, f * H2 - n2 / 2, n2, s2, ow); A = cv2.GaussianBlur(A, (3, 3), 0); B = cv2.GaussianBlur(B, (3, 3), 0)
            if A.std() < 1e-3 or B.std() < 1e-3 or A.shape[0] < 60 or B.shape[0] <= A.shape[0]: continue
            c = A.shape[0] // 4; r = cv2.matchTemplate(B, A[c:-c, 8:-8], cv2.TM_CCOEFF_NORMED); res.append(float(r.max()))
    except Exception as e: return p + (np.nan, np.nan, 0)
    return p + ((float(np.median(res)), float(np.min(res)), len(res)) if res else (np.nan, np.nan, 0))
if __name__ == "__main__":
    print("candidate pairs", len(R), "test wells with a candidate", len({r[0] for r in R}))
    with get_context("fork").Pool(9) as pool: o = pool.map(one, R, chunksize=8)
    d = pd.DataFrame(o, columns=["test", "W", "H", "lab", "W2", "H2", "part", "med", "mn", "n"]); d.to_parquet("/workspace/scratch/fx/dupscan.parquet"); d = d.sort_values("med", ascending=False); print(d.med.describe(percentiles=[.5, .9, .95, .99]).round(3).to_dict()); print(d.head(30).round(3).to_string())
