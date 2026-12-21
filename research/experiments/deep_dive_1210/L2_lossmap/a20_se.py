"""L2 lens: paired per-well standard errors of the fused - d10 ladder changes (plain, mode-reweighted, test mode x fam)."""
import pandas as pd, numpy as np, sys
sys.path.insert(0, '/workspace/scratch/diag/L2_lossmap'); from common import *
pf = pd.read_parquet(OUT + '/ladder_pw_fused.parquet'); pdd = pd.read_parquet(OUT + '/ladder_pw_d10.parquet'); v = pd.read_parquet(OUT + '/perwell_b12_full2.parquet')
mode = v.loc[pf.index, 'mode']
wm = pd.Series({i: P[m] / (mode == m).sum() for i, m in mode.items()}); wm /= wm.sum()
wt = v.loc[pf.index, 'w_test']
D = pd.DataFrame({'base': pf['base'] - pdd['base'], 'decision gap': (pf['selection'] - pf['base']) - (pdd['selection'] - pdd['base']),
                  'tracing gap': (pf['geometry'] - pf['base']) - (pdd['geometry'] - pdd['base']), 'coverage gap': pf['cover'] - pdd['cover'],
                  'selection level': pf['selection'] - pdd['selection']}) * 100
for nm, w in (('plain', pd.Series(1/len(D), index=D.index)), ('mode-rew', wm), ('test mode x fam', wt)):
    out = []
    for c in D.columns:
        m = (w * D[c]).sum(); se = np.sqrt((w**2 * (D[c] - m)**2).sum())
        out.append(f'{c} {m:+.3f} +- {se:.3f}')
    print(f'{nm:16s}: ' + ' | '.join(out))
