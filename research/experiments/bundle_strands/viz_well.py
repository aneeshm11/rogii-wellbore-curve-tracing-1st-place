"""One window of a held-out well, full width: scan (left) | zone (light yellow), annotated curves (green), kept candidates that pair (blue),
kept candidates that never pair anywhere in the well (red), dropped candidates that are annotated (orange).
  python viz_well.py <well> <window index among counted windows> <out.png> [scale 0.6]"""
import sys
sys.path.insert(0, '/workspace/rogii/work')
import numpy as np, pandas as pd
from PIL import Image
from lib import infer, data, store
wid, wi, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; SC = float(sys.argv[4]) if len(sys.argv) > 4 else 0.6
M = '/workspace/rogii/work/runs/merged/s13s_d10/val'
t = pd.read_parquet(M + '/cands_s2.parquet'); t = t[t.id == wid]; c = t[t.counted].copy(); c['kept'] = c.s2 >= 0.35; c['p'] = c.paired == 1
chs = c.groupby('ch').agg(nw=('p', 'size'), npair=('p', 'sum'), nkept=('kept', 'sum'), s2=('s2', 'mean')); spur = set(chs.index[(chs.npair == 0) & (chs.nkept >= 0.5 * chs.nw)]); miss = set(chs.index[(chs.npair >= 0.5 * chs.nw) & (chs.nkept == 0)])
yas = sorted(c.ya.unique()); ya = int(yas[min(wi, len(yas) - 1)]); print(wid, 'counted windows', len(yas), '| this window', ya, '| chains', len(chs), '| spurious chains', {int(k): round(float(chs.s2[k]), 2) for k in spur}, '| missed chains', {int(k): round(float(chs.s2[k]), 2) for k in miss})
w = {x['ya']: x for x in infer.load_dump(f'{M}/{wid}.npz')}[ya]; ann = data.Ann(wid)
with store.open_store(wid) as st: Wd = st.W; img = st.crop(ya, ya + 1600, 0, Wd)
lohi, z, ids = ann.crop(ya, ya + 1600, 0, Wd, min_rows=4); H = 1600
can = np.full((H, Wd, 3), 255, np.uint8)
for (x0, y0, x1, y1) in z:
    can[max(0, int(y0)):min(H, int(y1) + 1), max(0, int(x0)):min(Wd, int(x1) + 1)] = (255, 250, 205)
def dr(xrow, rows, col, wd=1):
    for r, x in zip(rows, xrow):
        xx = int(round(x))
        if 0 <= r < H and wd <= xx < Wd - wd: can[r:r + 2, xx - wd:xx + wd + 1] = col
for j in range(len(lohi)):
    ok = lohi[j, :, 1] >= lohi[j, :, 0]; rr = np.flatnonzero(ok); dr((lohi[j, rr, 0] + lohi[j, rr, 1]) / 2, rr, (0, 170, 0), 2)
tw = t[t.ya == ya]; lo = w['lo'].astype(np.float32); hi = w['hi'].astype(np.float32)
for r in tw.itertuples():
    k = int(r.k); pp = lo[k] >= 0; rr = np.flatnonzero(pp); x = lo[k, rr] + hi[k, rr] + 0.5
    if r.s2 >= 0.35 and int(r.ch) in spur: dr(x, rr * 2, (230, 0, 0), 1)
    elif r.s2 >= 0.35 and r.counted: dr(x, rr * 2, (40, 90, 255), 0)
    elif r.counted and int(r.ch) in miss: dr(x, rr * 2, (255, 140, 0), 1)
both = np.concatenate([img, np.full((H, 8, 3), 0, np.uint8), can], 1); im = Image.fromarray(both); im = im.resize((int(both.shape[1] * SC), int(H * SC)), Image.LANCZOS); im.save(out); print('saved', im.size, '| annotated curves in window', len(lohi), '| zone rectangles', len(z))
