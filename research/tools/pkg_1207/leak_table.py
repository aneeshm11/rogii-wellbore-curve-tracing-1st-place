"""Where is the score lost, by how sure the pipeline is about a well (clean share of its pseudo-annotation, known for
held-out AND test wells), for submission 9's pipeline and for d10: level, and what each perfect repair would give."""
import sys; sys.path.insert(0, '/workspace/rogii/work'); sys.path.insert(0, '/workspace/rogii/work/tools')
import numpy as np, pandas as pd
from lib import data
import stage2
pd.set_option('display.width', 250)
W = data.wells_table().set_index('id'); T = data.test_table().set_index('id'); G = '/workspace/scratch/geo/'
ps = pd.read_parquet('/workspace/rogii/work/pseudo/s11_h06_l02/wells.parquet').set_index('id')
def grp(cf):
    return np.where(cf.isna(), 'D none / < 0.5', np.where(cf < 0.5, 'D none / < 0.5', np.where(cf < 0.8, 'C 0.5-0.8', np.where(cf < 0.95, 'B 0.8-0.95', 'A >= 0.95'))))
tg = pd.Series(grp(ps.clean_frac.reindex(T.index)), index=T.index); tshare = tg.value_counts(normalize=True)
print('test wells by clean share of their pseudo-annotation (set s11):', tshare.round(3).to_dict())
def table(name, pf):
    d = pd.read_parquet(G + pf); win = d[d.kind == 'win'].set_index(['id', 'ya']); pr = d[d.kind == 'pair'].assign(one=1.0)
    den = (win.pairs + 0.5 * win.missed + 0.5 * win.spurious)
    sF = pr.groupby(['id', 'ya']).F.sum().reindex(win.index).fillna(0); n1 = pr.groupby(['id', 'ya']).one.sum().reindex(win.index).fillna(0)
    x = pd.DataFrame(dict(score=(sF / den).groupby('id').mean(), geo=(n1 / den).groupby('id').mean(),
                          nospur=(sF / (win.pairs + 0.5 * win.missed).replace(0, np.nan)).fillna(0).groupby('id').mean(),
                          nomiss=(sF / (win.pairs + 0.5 * win.spurious).replace(0, np.nan)).fillna(0).groupby('id').mean(),
                          F=pr.groupby('id').F.mean(), prec=pr.groupby('id').prec.mean(), rec=pr.groupby('id').rec.mean()))
    x['g'] = grp(ps.clean_frac.reindex(x.index)); x['mode'] = W.loc[x.index, 'mode']
    t = x.groupby('g').agg(wells=('score', 'size'), score=('score', 'mean'), F=('F', 'mean'), prec=('prec', 'mean'), rec=('rec', 'mean'))
    for c, lab in (('geo', 'if_F1'), ('nospur', 'if_no_spurious'), ('nomiss', 'if_no_missed')): t[lab] = (x.groupby('g')[c].mean() - t.score) * 100
    t['test_share'] = tshare.reindex(t.index); t['test_loss_pt'] = (1 - t.score) * t.test_share * 100
    for lab in ('if_F1', 'if_no_spurious', 'if_no_missed'): t[lab + '_test'] = t[lab] * t.test_share
    print(f'\n{name}: plain {x.score.mean():.4f} | test-share-weighted by group {float((t.score * t.test_share).sum()):.4f}')
    print(t.round(3).to_string()); return x
a = table('submission 9', 'pairs.parquet'); b = table('d10 single', 'pairs_d10.parquet')
j = a.join(b[['score', 'F', 'prec', 'rec']], rsuffix='_d')
print('\nd10 - submission 9 by group: ')
print(j.groupby('g').apply(lambda t: pd.Series(dict(wells=len(t), dscore=(t.score_d - t.score).mean() * 100, se=(t.score_d - t.score).std() / np.sqrt(len(t)) * 100, dF=(t.F_d - t.F).mean() * 100, dprec=(t.prec_d - t.prec).mean() * 100, drec=(t.rec_d - t.rec).mean() * 100))).round(3).to_string())
