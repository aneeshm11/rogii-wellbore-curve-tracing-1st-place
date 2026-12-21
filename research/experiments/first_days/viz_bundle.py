import sys, os, numpy as np, pandas as pd, cv2
sys.path.insert(0, '/workspace/rogii/work'); sys.path.insert(0, '/workspace/rogii/work/tools'); sys.path.insert(0, '/workspace/rogii/work/eda')
from lib import infer, store, mt, imio
import stage2, viz
wid, ya, x0, x1, r0, r1, Z = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
M = '/workspace/rogii/work/runs/merged/s06m2_c03_c04/val'
d = pd.read_parquet(f'{M}/cands_s2.parquet', columns=['id', 'ya', 'k', 's2']); d = d[(d.id == wid) & (d.ya == ya)]
w = {w_['ya']: w_ for w_ in infer.load_dump(f'{M}/{wid}.npz')}[ya]
st = store.open_store(wid); img = st.crop(ya + r0, ya + r1, x0, x1); st.close()
curves, zone = imio.load_ann(wid)
def up(a): return cv2.resize(a, None, fx=Z, fy=Z, interpolation=cv2.INTER_NEAREST)
raw = up(img)
PAL = viz.PAL
def draw(lines):
    o = np.full_like(raw, 255)
    for k, parts in enumerate(lines):
        for a in parts:
            m = (a[:, 1] >= ya + r0 - 20) & (a[:, 1] <= ya + r1 + 20)
            if m.sum() < 2: continue
            q = a[m].astype(np.float64).copy(); q[:, 0] = (q[:, 0] - x0) * Z; q[:, 1] = (q[:, 1] - ya - r0) * Z
            cv2.polylines(o, [np.rint(q).astype(np.int32).reshape(-1, 1, 2)], False, PAL[k % len(PAL)], 2, cv2.LINE_AA)
    return o
ann = draw([[np.asarray(p, float) for p in c] for c in curves])
pred = draw([stage2.decode(w, int(r.k)) for r in d[d.s2 >= 0.35].itertuples()])
sep = np.zeros((raw.shape[0], 6, 3), np.uint8)
o = np.concatenate([raw, sep, ann, sep, pred], 1)
out = f'/workspace/scratch/viz/bundle_{wid}_{ya}_{r0}.png'; cv2.imwrite(out, o[:, :, ::-1]); print(out, o.shape)
