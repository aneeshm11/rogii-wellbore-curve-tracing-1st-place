"""Paired comparison of dedup variants with s33's version: b12 (production tables) and the 925 unseen-template wells (hf_r0 tables)."""
import sys, hashlib
sys.path.insert(0, '/workspace/rogii/work')
import numpy as np, pandas as pd
from lib import data
P = data.TEST_MODE_P; wt = data.wells_table().set_index('id'); tr = wt[wt.part != 'b12']; fam = tr.groupby(['W', 'mode']).size()
def pair(x, y, label):
    ids = x.index.intersection(y.index); d = (x[ids] - y[ids]) * 100; m = wt['mode'].reindex(ids)
    n_m = m.value_counts(); w = np.array([P.get(k, 0) / n_m[k] for k in m]); w /= w.sum()
    dm = float((d * w).sum()); se = float(np.sqrt((w ** 2 * (d - dm) ** 2).sum())); h = np.array([int(hashlib.md5(i.encode()).hexdigest()[:8], 16) % 2 for i in ids])
    print(f"{label}: n {len(ids)} | plain {d.mean():+.3f} +- {d.std() / np.sqrt(len(d)):.3f} | rew {dm:+.3f} +- {se:.3f} | halves {d[h == 0].mean():+.3f} / {d[h == 1].mean():+.3f} | changed wells {int((d.abs() > 0.01).sum())} | "
          + " ".join(f"{k}:{d[(m == k).values].mean():+.2f}" for k in sorted(m.unique())))
for t in sys.argv[1:]:
    for res, ref, lab in (('res', 'WA37_j512', 'b12'), ('res_hf', 's33', 'unseen925')):
        try:
            x = pd.read_parquet(f'/workspace/scratch/g1/{res}/{t}.parquet').s; y = pd.read_parquet(f'/workspace/scratch/g1/{res}/{ref}.parquet').s
            pair(x, y, f'{t} - s33 [{lab}]')
        except Exception as e:
            print(t, lab, 'missing', e)
