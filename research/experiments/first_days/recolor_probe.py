import sys, os, time, json, numpy as np, pandas as pd
sys.path.insert(0, '/workspace/rogii/work'); sys.path.insert(0, '/workspace/rogii/work/tools')
from lib import infer, store, mt, imio
import stage2
M = '/workspace/rogii/work/runs/merged/s06m2_c03_c04/val'
d = pd.read_parquet(f'{M}/cands_s2.parquet', columns=['id', 'ya', 'k', 's2'])
m = mt.M()
KW = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
for item in sys.argv[1].split(','):
    wid, ya = item.split(':'); ya = int(ya)
    w = {w_['ya']: w_ for w_ in infer.load_dump(f'{M}/{wid}.npz')}[ya]
    g = d[(d.id == wid) & (d.ya == ya)]; p = np.zeros(len(w['prob']), np.float32); p[g.k.values] = g.s2.values
    w2 = dict(w); w2['prob'] = p
    st = store.open_store(wid); img = st.crop(ya, min(st.H, ya + 1600), 0, st.W); st.close()
    FN = {'rib': infer.track_ribbons, 'sort': infer.sort_bundles}.get(os.environ.get('RIB'), infer.recolor_bundles)
    t0 = time.time(); w3, ch = FN(w2, 0.35, img, debug=True, **KW); dt = time.time() - t0
    curves, zone = imio.load_ann(wid); zc = dict((int(a), b) for a, b in mt.windows(np.asarray(zone, float))).get(ya)
    if zc is None: print(wid, ya, 'not scored'); continue
    G = m._Parts(mt.to_arrays(curves)).window(zc)
    def score(ww):
        P = []
        for k in np.flatnonzero(p >= 0.35):
            parts = stage2.decode(ww, int(k)); arr = mt.to_arrays([parts]) if parts else None
            if not arr: continue
            c = m._prepare_sampled([m._Sampled(*m._sample_curve(arr[0]))], zc)
            if c is not None: P.append(c)
        F, _, _ = mt.f_matrix(G, P); Ft = np.where(F >= 0.5, F, 0)
        return m._assign(Ft, len(G), len(P))
    a, b = score(w2), score(w3)
    print(f'{wid} {ya}: kept {int((p >= 0.35).sum())} annotated {len(G)} | rows re-dealt {ch} | window score {a[0]:.4f} -> {b[0]:.4f} (pairs {a[1]} -> {b[1]}) | {dt:.2f}s')
