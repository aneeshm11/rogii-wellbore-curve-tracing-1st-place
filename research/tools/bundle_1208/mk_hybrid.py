"""Hybrid score tables for a substituted single pipeline: wells WITHOUT substituted regions take the second-stage scores
of the base pipeline (their candidates are bit-identical), so that only treated wells change.
  python mk_hybrid.py <substituted merged name> <substituted run (for _sub.parquet)> [base merged name = s13s_d10]"""
import sys
import pandas as pd, numpy as np
R = '/workspace/rogii/work/runs/'; V, RUN = sys.argv[1], sys.argv[2]; BASE = sys.argv[3] if len(sys.argv) > 3 else 's13s_d10'
for side, tag in (('val', 'fvall'), ('test', 'ftest')):
    sub = pd.read_parquet(f'{R}{RUN}/pred_{tag}/_sub.parquet'); touched = set(sub.id[sub.regions_done > 0])
    a = pd.read_parquet(f'{R}merged/{BASE}/{side}/cands_s2.parquet'); b = pd.read_parquet(f'{R}merged/{V}/{side}/cands_s2.parquet')
    un = ~b.id.isin(touched); key = ['id', 'ya', 'k']; m = b.loc[un, key].merge(a[key + ['s2', 'prob', 'x_mean']], on=key, how='left'); bb = b.loc[un]
    ok = m.s2.notna().values; same = np.isclose(m.prob.values, bb.prob.values, equal_nan=True) & np.isclose(m.x_mean.values, bb.x_mean.values, equal_nan=True)
    assert ok.all() and same.all() and int(un.sum()) == int((~a.id.isin(touched)).sum()), (side, int(ok.sum()), int(same.sum()), int(un.sum()))
    h = b.copy(); h.loc[un, 's2'] = m.s2.values; h.to_parquet(f'{R}merged/{V}/{side}/cands_s2h.parquet')
    print(f'{side}: wells {b.id.nunique()} | with substitutions {len(touched)} | rows of untouched wells {int(un.sum())}, all identical to the base table | hybrid table written')
