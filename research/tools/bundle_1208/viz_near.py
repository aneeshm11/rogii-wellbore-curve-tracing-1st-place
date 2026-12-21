"""Windows where a confidently kept candidate lies on an annotated curve but pairs with F < 0.5, in the interior of the
annotated stretch.  Picture per case: scan | annotation (green; other annotated curves grey) + this candidate (magenta) + other kept candidates (blue).
  python viz_near.py <rank list, comma> <out prefix>"""
import sys, os
sys.path.insert(0, '/workspace/rogii/work')
import numpy as np, pandas as pd
from PIL import Image
from lib import infer, data, store
M = '/workspace/rogii/work/runs/merged/s13s_d10/val'; B = '/workspace/scratch/bundle'
t = pd.read_parquet(M + '/cands_s2.parquet'); f = pd.read_parquet(B + '/inside_val_d10.parquet')
t = t.merge(f[['id', 'ya', 'k', 'inside']], on=['id', 'ya', 'k'], how='left'); t['inside'] = t.inside.fillna(False).astype(bool)
c = t[t.counted & ~t.inside].copy(); c['kept'] = c.s2 >= 0.35; c['p'] = c.paired == 1; rows = []
for (wid, ch), g in c.groupby(['id', 'ch']):
    g = g.sort_values('ya')
    if len(g) < 4 or g.p.mean() < 0.5: continue
    p = g.p.values; k = g.kept.values; n = len(g); first = int(np.argmax(p)); last = n - 1 - int(np.argmax(p[::-1]))
    for i in range(first + 1, last):
        if k[i] and not p[i] and g.bestF.values[i] > 0: rows.append(dict(id=wid, ya=int(g.ya.values[i]), k=int(g.k.values[i]), bestF=float(g.bestF.values[i]), s2=float(g.s2.values[i])))
d = pd.DataFrame(rows).groupby('id').head(2).reset_index(drop=True); print(len(rows), 'cases;', len(d), 'after at most two per well')
for rk in [int(x) for x in sys.argv[1].split(',')]:
    e = d.iloc[rk]; wid, ya, k = e.id, int(e.ya), int(e.k)
    w = {x['ya']: x for x in infer.load_dump(f'{M}/{wid}.npz')}[ya]; ann = data.Ann(wid); kept = t[(t.id == wid) & (t.ya == ya) & (t.s2 >= 0.35)].k.values
    lo = w['lo'].astype(np.float32); hi = w['hi'].astype(np.float32); pp = lo >= 0; px = lo + hi + 0.5
    lohi, z, ids = ann.crop(ya, ya + 1600, 0, 100000, min_rows=4); gp = lohi[..., 1] >= lohi[..., 0]; gx = (lohi[..., 0] + lohi[..., 1]) / 2
    xs = px[k][pp[k]]; xa = int(max(0, xs.min() - 70)); xb = int(xs.max() + 70); R = lo.shape[1]
    with store.open_store(wid) as st: img = st.crop(ya, ya + 2 * R, xa, xb)
    S = 2; img = np.repeat(img[::2], S, axis=1); H, W = img.shape[:2]; p1 = np.full_like(img, 255)
    def dr(xrow, pres, col, step, wd=1):
        for r in range(0, len(pres)):
            if not pres[r]: continue
            yy = r // step if step == 2 else r; xx = int(round((xrow[r] - xa + 0.5) * S))
            if 0 <= yy < H and wd <= xx < W - wd: p1[yy, xx - wd:xx + wd + 1] = col
    # distance of every annotated curve to the candidate decides which one is "its" curve
    best = None
    for j in range(len(gx)):
        rr = np.arange(0, 2 * R, 2); both = pp[k] & gp[j][rr]; hit = (np.abs(px[k] - gx[j][rr]) <= 4) & both
        if best is None or hit.sum() > best[0]: best = (int(hit.sum()), j, int(both.sum()), int(gp[j][rr].sum()))
    for j in range(len(gx)): dr(gx[j], gp[j], (0, 170, 0) if j == best[1] else (175, 175, 175), 2, 1 if j == best[1] else 0)
    for kk in kept:
        if kk != k: dr(px[kk], pp[kk], (60, 120, 255), 1, 0)
    dr(px[k] + 3, pp[k], (230, 0, 200), 1, 1)                    # shifted 3 px right so that it does not hide the annotation
    Image.fromarray(np.concatenate([img, np.full((H, 6, 3), 0, np.uint8), p1], 1)).save(f'{sys.argv[2]}_{rk}.png')
    print(f'case {rk}: {wid} window {ya} cand {k} | s2 {e.s2:.2f} bestF {e.bestF:.2f} | candidate rows {int(pp[k].sum())} | its annotated curve: rows {best[3]} of {R}, common rows {best[2]}, within 4 px {best[0]} | annotated curves in window {len(gx)} | kept candidates {len(kept)} | image {(H, 2 * W + 6)}')
