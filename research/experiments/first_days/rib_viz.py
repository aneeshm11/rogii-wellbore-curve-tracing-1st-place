import sys, os, json, numpy as np, pandas as pd, cv2
sys.path.insert(0, '/workspace/rogii/work'); sys.path.insert(0, '/workspace/rogii/work/tools')
from lib import infer, store, mt, imio
import stage2
M = '/workspace/rogii/work/runs/merged/s06m2_c03_c04/val'
wid, ya, k, gj, r0, r1, Z = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
KW = json.loads(sys.argv[8]) if len(sys.argv) > 8 else {}
d = pd.read_parquet(f'{M}/cands_s2.parquet', columns=['id', 'ya', 'k', 's2'])
m = mt.M()
w = {w_['ya']: w_ for w_ in infer.load_dump(f'{M}/{wid}.npz')}[ya]
g = d[(d.id == wid) & (d.ya == ya)]; p = np.zeros(len(w['prob']), np.float32); p[g.k.values] = g.s2.values
w2 = dict(w); w2['prob'] = p
st = store.open_store(wid); img = st.crop(ya, min(st.H, ya + 1600), 0, st.W); st.close()
w3, ch = infer.track_ribbons(w2, 0.35, img, **KW)
curves, zone = imio.load_ann(wid); zc = dict((int(a), b) for a, b in mt.windows(np.asarray(zone, float)))[ya]
G = m._Parts(mt.to_arrays(curves)).window(zc)
gp = G[gj].pts
yy = np.sort(gp[:, 1] - ya); r0 = int(yy[len(yy) // 3]); r1 = r0 + (int(sys.argv[6]) - int(sys.argv[5])); sel = (gp[:, 1] >= ya + r0) & (gp[:, 1] < ya + r1)
x0 = int(gp[sel, 0].min()) - 30; x1 = int(gp[sel, 0].max()) + 30
crop = img[r0:r1, x0:x1]
def panel(ww, title):
    o = cv2.resize(crop, None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST).copy()
    o = (255 - (255 - o.astype(np.float32)) * 0.45).astype(np.uint8)
    parts = stage2.decode(ww, k)
    for a in parts:
        q = a.astype(np.float64).copy(); q[:, 0] = (q[:, 0] - x0) * Z; q[:, 1] = (q[:, 1] - ya - r0) * Z
        cv2.polylines(o, [np.rint(q).astype(np.int32).reshape(-1, 1, 2)], False, (0, 150, 0), 2, cv2.LINE_AA)
    q = gp[sel].copy(); q[:, 0] = (q[:, 0] - x0) * Z; q[:, 1] = (q[:, 1] - ya - r0) * Z
    for x_, y_ in q[::2]:
        cv2.circle(o, (int(x_), int(y_)), 1, (0, 0, 255), -1)
    cv2.putText(o, title, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return o
a = panel(w2, 'mask'); b = panel(w3, 'tracked')
sep = np.zeros((a.shape[0], 6, 3), np.uint8)
raw = cv2.resize(crop, None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST)
o = np.concatenate([raw, sep, a, sep, b], 1)
out = f'/workspace/scratch/viz/rib_{wid}_{ya}_{k}.png'; cv2.imwrite(out, o[:, :, ::-1]); print(out, o.shape, 'rows moved', ch)
lo, hi = w['lo'][k], w['hi'][k]; l3, h3 = w3['lo'][k], w3['hi'][k]
rr = np.arange(r0 // 2, r1 // 2)
print('mask run width (cells) in the slice: median', np.median((hi - lo)[rr][lo[rr] >= 0]), '| tracked', np.median((h3 - l3)[rr][l3[rr] >= 0]), '| rows changed in the slice', int(((l3 != lo) | (h3 != hi))[rr].sum()), 'of', len(rr))
