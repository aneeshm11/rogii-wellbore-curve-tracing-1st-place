"""Pictures of WHERE a kept bundle candidate is more than 4 px from its paired annotated strand.
For the n-th worst region (by far rows): scan x6 with ALL annotated strands (thin grey), one annotated strand (green) and its paired
prediction (magenta), around the longest far stretch.   python viz_far.py <merged val dir> <inside flags> <rank> <out.png>"""
import sys, os
sys.path.insert(0, '/workspace/rogii/work')
import numpy as np, pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from lib import infer, data, store
M, FL, RANK, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
L = pd.read_parquet(os.environ.get('LS', '/workspace/scratch/bundle/loss_split_base.parquet')); L = L[L.F.notna()].copy(); L['far'] = L.p_far + L.g_far
L = L[(L.F > 0.6) & (L.F < 0.92)].sort_values('far', ascending=False).reset_index(drop=True)
# spread the picks over wells: take the worst pair of each well, then rank
L = L.groupby('id').head(1).reset_index(drop=True); e = L.iloc[RANK]; wid, ya = e.id, int(e.ya)
T = pd.read_parquet(M + '/cands_s2.parquet')[['id', 'ya', 'k', 's2']].merge(pd.read_parquet(FL), on=['id', 'ya', 'k']); T = T[(T.id == wid) & (T.ya == ya) & T.inside & (T.s2 >= 0.35)]
w = {x['ya']: x for x in infer.load_dump(f'{M}/{wid}.npz')}[ya]; ann = data.Ann(wid)
lohi, z, ids = ann.crop(ya, ya + 1600, 0, 100000, min_rows=4); glo = lohi[:, 0:1600:2, 0]; ghi = lohi[:, 0:1600:2, 1]; gpA = ghi >= glo; gxA = (glo + ghi) / 2.0
best = None
for reg, q in T.groupby('reg'):
    ks = q.k.values; lo = w['lo'][ks].astype(np.float32); hi = w['hi'][ks].astype(np.float32); pp = lo >= 0; px = lo + hi + 0.5
    x0 = float(np.where(pp, 2 * lo, 1e9).min()) - 12; x1 = float(np.where(pp, 2 * hi + 1, -1e9).max()) + 12
    gin = gpA & (gxA >= x0) & (gxA <= x1); gs = np.flatnonzero(gin.sum(1) >= 0.8 * np.maximum(1, gpA.sum(1)))
    if len(gs) == 0: continue
    gx = gxA[gs]; gp = gpA[gs]; n, m = len(ks), len(gs); hit = np.zeros((n, m))
    for i in range(n): hit[i] = ((np.abs(px[i][None] - gx) <= 4.0) & pp[i][None] & gp).sum(1)
    P = hit / np.maximum(1, pp.sum(1))[:, None]; Rr = hit / np.maximum(1, gp.sum(1))[None]; Fm = np.where(P + Rr > 0, 2 * P * Rr / np.maximum(P + Rr, 1e-9), 0); Ft = np.where(Fm >= 0.5, Fm, 0)
    r, c = linear_sum_assignment(-Ft)
    for i, j in zip(r, c):
        if Ft[i, j] < 0.5: continue
        far = pp[i] & gp[j] & (np.abs(px[i] - gx[j]) > 4.0)
        if best is None or far.sum() > best[0]: best = (int(far.sum()), far, px[i], pp[i], gx[j], gp[j], x0, x1, float(Fm[i, j]), gx, gp, px, pp)
nfar, far, pxi, ppi, gxj, gpj, x0, x1, Fij, gxs, gps, pxs, pps = best
rows = np.flatnonzero(far); 
# longest run of far rows
runs = np.split(rows, np.flatnonzero(np.diff(rows) > 3) + 1); run = max(runs, key=len); rc = int((run[0] + run[-1]) // 2); r0 = max(0, rc - 45); r1 = min(800, r0 + 90)
xs = np.concatenate([pxi[r0:r1][ppi[r0:r1]], gxj[r0:r1][gpj[r0:r1]]]); xa = int(max(0, xs.min() - 14)); xb = int(xs.max() + 14)
ZX, ZY = 8, 8
with store.open_store(wid) as st: img = st.crop(ya + 2 * r0, ya + 2 * r1, xa, xb)
big = np.repeat(np.repeat(img, ZX, axis=1), ZY // 2 * 1, axis=0); H, W = big.shape[:2]
def draw(p, xrow, pres, col, wd=1):
    for r in range(r0, r1):
        if not pres[r]: continue
        yy = (r - r0) * ZY // 2 * 2 // 1 if False else (2 * (r - r0)) * (ZY // 2); xx = int(round((xrow[r] - xa + 0.5) * ZX))
        if 0 <= yy < H - ZY and wd <= xx < W - wd: p[yy:yy + ZY, xx - wd:xx + wd + 1] = col
p1 = np.full_like(big, 255); p2 = (big.astype(np.float32) * 0.45 + 255 * 0.55).astype(np.uint8)
for k in range(len(gxs)): draw(p1, gxs[k], gps[k], (170, 170, 170)); draw(p2, gxs[k], gps[k], (120, 120, 120), 0)
for k in range(len(pxs)): draw(p1, pxs[k], pps[k], (120, 170, 255), 0)
draw(p1, gxj, gpj, (0, 160, 0), 1); draw(p1, pxi, ppi, (230, 0, 200), 1); draw(p2, gxj, gpj, (0, 160, 0), 1); draw(p2, pxi, ppi, (230, 0, 200), 1)
sep = np.full((H, 8, 3), 0, np.uint8); Image.fromarray(np.concatenate([big, sep, p2, sep, p1], 1)).save(OUT)
print(f'{wid} window {ya} | pair F {Fij:.3f} | far rows {nfar} of {int((ppi & gpj).sum())} common | longest far stretch {len(run)} mask rows at {2 * run[0]}..{2 * run[-1]} | strands {len(gxs)}, kept candidates {len(pxs)} | view rows {2 * r0}..{2 * r1}, x {xa}..{xb} | image {(H, 3 * W + 16)}')
