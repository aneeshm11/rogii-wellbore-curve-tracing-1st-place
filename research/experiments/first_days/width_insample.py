import sys, os
sys.path.insert(0, '/workspace/rogii/work'); sys.path.insert(0, '/workspace/rogii/work/tools')
import pandas as pd, numpy as np
from multiprocessing import get_context
from lib import data, mt
import stage2
R = '/workspace/rogii/work/runs'
W = data.wells_table().set_index('id')
def run(pred, tau=0.6):
    d = pd.read_parquet(f'{pred}/cands.parquet', columns=['id', 'ya', 'k', 'prob'])
    parts = W.loc[sorted(d.id.unique()), 'part'].unique()
    sol = pd.concat([pd.read_csv(f'/workspace/rogii/data/train_curves_{p}.csv', dtype={'id': str}) for p in parts])
    sol = sol[sol.id.isin(d.id.unique())]
    pool = get_context('fork').Pool(8)
    mean, pw = stage2.score_with(pred, d, 'prob', tau, sol, pool=pool); pool.close(); pool.join()
    return pd.Series(pw).dropna()
a = run(f'{R}/c01_r3/pred_ftr'); a.to_frame('s').to_parquet('/workspace/scratch/c01r3_ftr_raw_perwell.parquet')
os.environ['MIN_PROB'] = '0.05'
b = pd.read_parquet(f'{R}/c01_r3/pred_fvall/s2_perwell.parquet')
bcol = [c for c in b.columns if c.startswith('prob_0.6')][0]; b = b[bcol].dropna()
def grp(s):
    w = W.loc[s.index]
    out = {}
    for name, m in (('<=1024', w.W <= 1024), ('1025-1728', (w.W > 1024) & (w.W <= 1728)), ('1729-2048', (w.W > 1728) & (w.W <= 2048)), ('>2048', w.W > 2048)):
        out[name] = (int(m.sum()), round(float(s[m.values].mean()), 3) if m.sum() else None)
    return out
print('c01_r3 raw (prob >= 0.6) by scan width')
print('  in-sample training wells:', grp(a))
print('  held-out b12            :', grp(b))
for mo in ('rgb', 'bw', 'pal'):
    print(f'  {mo}: in-sample', grp(a[(W.loc[a.index, "mode"] == mo).values]), '| held-out', grp(b[(W.loc[b.index, "mode"] == mo).values]))
