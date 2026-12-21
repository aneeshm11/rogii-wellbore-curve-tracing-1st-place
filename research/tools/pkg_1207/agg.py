import sys; sys.path.insert(0, '/workspace/rogii/work'); sys.path.insert(0, '/workspace/rogii/work/tools')
import numpy as np, pandas as pd
from lib import data
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
W = data.wells_table().set_index('id')
d = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else '/workspace/scratch/geo/pairs.parquet')
TEST_MODE_P = {"bw":0.192,"gray":0.004,"pal":0.184,"rgb":0.569,"rgba":0.051}
def rew(s):
    m = W.loc[s.index, 'mode']; a = 0; t = 0
    for k, p in TEST_MODE_P.items():
        v = s[m == k]
        if len(v): a += p * v.mean(); t += p
    return a / t
win = d[d.kind == 'win'].set_index(['id', 'ya']); pr = d[d.kind == 'pair']
den = (win.pairs + 0.5 * win.missed + 0.5 * win.spurious)
def score(col):
    sF = pr.groupby(['id', 'ya'])[col].sum().reindex(win.index).fillna(0)
    s = (sF / den).groupby('id').mean(); return s
base = score('F'); print('base: plain %.4f rew %.4f | check f0: %.4f' % (base.mean(), rew(base), score('f0').mean()))
for c, lab in (('f_ext', 'depth extents equal'), ('f_near', 'near misses 4-8 px hit'), ('f_mid', 'mid 8-24 px hit'), ('f_far', 'far > 24 px hit')):
    s = score(c); print(f'{lab:28s}: plain +{(s.mean()-base.mean())*100:.2f}  rew +{(rew(s)-rew(base))*100:.2f}')
pr = pr.assign(one=1.0); s = score('one'); print(f'{"all pairs F=1":28s}: plain +{(s.mean()-base.mean())*100:.2f}  rew +{(rew(s)-rew(base))*100:.2f}')
# split the extent class: predicted too short vs too long, top vs bottom
tot_g = pr.ng.sum(); tot_p = pr.np_.sum()
print('\npoint mass (share of all annotated / predicted points in pairs):')
for c in ('g_ext', 'g_near', 'g_mid', 'g_far'): print(f'  annotated points missed, {c[2:]:5s}: {pr[c].sum() / tot_g * 100:.2f} %')
for c in ('p_ext', 'p_near', 'p_mid', 'p_far'): print(f'  predicted points off,    {c[2:]:5s}: {pr[c].sum() / tot_p * 100:.2f} %')
print('\npairs by F band: share of pairs, share of (1-F) mass')
b = pd.cut(pr.F, [0.49, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995, 1.0]); t = pr.groupby(b, observed=True).agg(n=('F', 'size'), loss=('F', lambda s: float((1 - s).sum())), prec=('prec', 'mean'), rec=('rec', 'mean'), ext_g=('g_ext', 'sum'), near_g=('g_near', 'sum'), mid_g=('g_mid', 'sum'), far_g=('g_far', 'sum'), ext_p=('p_ext', 'sum'), near_p=('p_near', 'sum'), mid_p=('p_mid', 'sum'), far_p=('p_far', 'sum'), ng=('ng', 'sum'))
t['n_share'] = t.n / t.n.sum(); t['loss_share'] = t.loss / t.loss.sum()
print(t[['n', 'n_share', 'loss_share', 'prec', 'rec']].round(3).to_string())
print('\nwithin F band: missed annotated points by class (share of the band\'s annotated points) and predicted off points')
for c in ('ext_g', 'near_g', 'mid_g', 'far_g', 'ext_p', 'near_p', 'mid_p', 'far_p'): t[c] = t[c] / t.ng
print(t[['ext_g', 'near_g', 'mid_g', 'far_g', 'ext_p', 'near_p', 'mid_p', 'far_p']].round(3).to_string())
# spikiness: annotated points per row of depth span
pr = pr.assign(spk=pr.ng / pr.gspan.clip(lower=1), mode=W.loc[pr.id, 'mode'].values)
b = pd.cut(pr.spk, [0, 1.05, 1.2, 1.5, 2, 3, 5, 100]); t = pr.groupby(b, observed=True).agg(n=('F', 'size'), F=('F', 'mean'), loss=('F', lambda s: float((1 - s).sum())), near=('g_near', 'sum'), mid=('g_mid', 'sum'), far=('g_far', 'sum'), ext=('g_ext', 'sum'), ng=('ng', 'sum'))
t['loss_share'] = t.loss / t.loss.sum(); 
for c in ('near', 'mid', 'far', 'ext'): t[c] = t[c] / t.ng
print('\nby path length per row of depth (1 = straight down; > 2 = spiky):'); print(t[['n', 'F', 'loss_share', 'near', 'mid', 'far', 'ext']].round(3).to_string())
print('\nby mode:'); print(pr.groupby('mode').agg(n=('F', 'size'), F=('F', 'mean'), prec=('prec', 'mean'), rec=('rec', 'mean'), spk=('spk', 'median')).round(4).to_string())
ms = d[d.kind == 'miss']; sp = d[d.kind == 'spur']
print('\nunmatched annotated curves: %d | best F with a kept prediction: 0 %.2f, (0, 0.2) %.2f, [0.2, 0.5) %.2f | recall >= 0.5 by some kept prediction: %.2f' % (len(ms), (ms.bestF == 0).mean(), ((ms.bestF > 0) & (ms.bestF < 0.2)).mean(), (ms.bestF >= 0.2).mean(), (ms.bestR >= 0.5).mean()))
print('unmatched predictions: %d | best F with an annotated curve: 0 %.2f, (0, 0.2) %.2f, [0.2, 0.5) %.2f | precision >= 0.5 vs some annotated curve: %.2f' % (len(sp), (sp.bestF == 0).mean(), ((sp.bestF > 0) & (sp.bestF < 0.2)).mean(), (sp.bestF >= 0.2).mean(), (sp.bestP >= 0.5).mean()))
