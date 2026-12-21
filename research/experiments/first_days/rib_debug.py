import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, '/workspace/rogii/work'); sys.path.insert(0, '/workspace/rogii/work/tools')
from lib import infer, store, mt, imio
import stage2
M = '/workspace/rogii/work/runs/merged/s06m2_c03_c04/val'
d = pd.read_parquet(f'{M}/cands_s2.parquet', columns=['id', 'ya', 'k', 's2'])
m = mt.M()
wid, ya = sys.argv[1], int(sys.argv[2]); KW = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
w = {w_['ya']: w_ for w_ in infer.load_dump(f'{M}/{wid}.npz')}[ya]
g = d[(d.id == wid) & (d.ya == ya)]; p = np.zeros(len(w['prob']), np.float32); p[g.k.values] = g.s2.values
w2 = dict(w); w2['prob'] = p
st = store.open_store(wid); img = st.crop(ya, min(st.H, ya + 1600), 0, st.W); st.close()
w3, ch = infer.track_ribbons(w2, 0.35, img, debug=True, **KW)
curves, zone = imio.load_ann(wid); zc = dict((int(a), b) for a, b in mt.windows(np.asarray(zone, float)))[ya]
G = m._Parts(mt.to_arrays(curves)).window(zc)
# colour under every annotated curve (modal quantised colour)
gcol = []
for c in G:
    x = np.clip(np.rint(c.pts[:, 0]).astype(int), 0, img.shape[1] - 1); y = np.clip(np.rint(c.pts[:, 1] - ya).astype(int), 0, img.shape[0] - 1)
    px = img[y, x]; ink = px.min(-1) < 200
    if ink.sum() < 10: gcol.append(None); continue
    q = infer._quant(px[ink]); u, cnt = np.unique(q, return_counts=True); b = u[cnt.argmax()]
    gcol.append((np.median(px[ink][q == b], 0).astype(int).tolist(), round(float(cnt.max() / ink.sum()), 2)))
def pairs(ww):
    ks = [int(k) for k in np.flatnonzero(p >= 0.35)]; P = []; kk = []
    for k in ks:
        parts = stage2.decode(ww, k); arr = mt.to_arrays([parts]) if parts else None
        if not arr: continue
        c = m._prepare_sampled([m._Sampled(*m._sample_curve(arr[0]))], zc)
        if c is not None: P.append(c); kk.append(k)
    F, pr, rc = mt.f_matrix(G, P)
    from scipy.optimize import linear_sum_assignment
    Ft = np.where(F >= 0.5, F, 0); r, c = linear_sum_assignment(-Ft)
    return {kk[i]: (j, round(float(F[i, j]), 3), round(float(pr[i, j]), 3), round(float(rc[i, j]), 3)) for i, j in zip(r, c) if Ft[i, j] >= 0.5}, m._assign(Ft, len(G), len(P))[0]
a, sa = pairs(w2); b, sb = pairs(w3)
print(f'window score {sa:.4f} -> {sb:.4f}')
print('annotated curves: modal ink colour (share):', gcol)
act = np.flatnonzero(p >= 0.1)
for k in sorted(set(a) | set(b)):
    print(f'  cand {k} (active idx {int(np.flatnonzero(act == k)[0])}): before {a.get(k)} -> after {b.get(k)} | x median {int(2 * np.median((w["lo"][k][w["lo"][k] >= 0] + w["hi"][k][w["lo"][k] >= 0]) / 2))} -> {int(2 * np.median((w3["lo"][k][w3["lo"][k] >= 0] + w3["hi"][k][w3["lo"][k] >= 0]) / 2))}')
