"""Compare the base decoder with an alternative on the same kept candidates, pair by pair (annotated curve identity):
scores of each, the per-pair oracle (best decode per annotated curve), and which curves prefer which decode."""
import sys; sys.path.insert(0, '/workspace/rogii/work')
import numpy as np, pandas as pd
from lib import data
pd.set_option('display.width', 250)
W = data.wells_table().set_index('id'); G = '/workspace/scratch/geo/'
TEST_MODE_P = {"bw":0.192,"gray":0.004,"pal":0.184,"rgb":0.569,"rgba":0.051}
def rew(s):
    m = W.loc[s.index, 'mode']; a = 0; t = 0
    for k, p in TEST_MODE_P.items():
        v = s[m == k]
        if len(v): a += p * v.mean(); t += p
    return a / t
def load(f):
    d = pd.read_parquet(G + f); win = d[d.kind == 'win'].set_index(['id', 'ya']); pr = d[d.kind == 'pair'].copy()
    pr['key'] = pr.id + '_' + pr.ya.astype(int).astype(str) + '_' + pr.gx.round(1).astype(str) + '_' + pr.ng.astype(int).astype(str)
    return win, pr
def wscore(win, sF):
    den = (win.pairs + 0.5 * win.missed + 0.5 * win.spurious); return (sF.reindex(win.index).fillna(0) / den).groupby('id').mean()
wb, pb = load('pairs_d10.parquet'); sb = wscore(wb, pb.groupby(['id', 'ya']).F.sum())
print(f'base decoder: {sb.mean():.4f} / {rew(sb):.4f} | pairs {len(pb)}')
pb['spk'] = pb.ng / pb.gspan.clip(lower=1); pb['pspk'] = pb.np_ / pb.pspan.clip(lower=1)
for name in sys.argv[1:]:
    try: wa, pa = load(f'pairs_d10_{name}.parquet')
    except Exception as e: print(name, 'missing'); continue
    sa = wscore(wa, pa.groupby(['id', 'ya']).F.sum())
    j = pb.merge(pa[['key', 'F', 'prec', 'rec', 'np_']].drop_duplicates('key'), on='key', how='left', suffixes=('', '_a'))
    both = j.F_a.notna()
    j['best'] = np.where(both, np.maximum(j.F, j.F_a.fillna(0)), j.F)
    so = wscore(wb, j.groupby(['id', 'ya']).best.sum())
    d = (sa - sb).dropna()
    print(f'\n== {name}: {sa.mean():.4f} / {rew(sa):.4f} (paired {d.mean()*100:+.2f} +- {d.std()/np.sqrt(len(d))*100:.2f}; wells up {int((d > 0.002).sum())} down {int((d < -0.002).sum())}) | pairs {len(pa)}, missed {int(wa.missed.sum())} (base {int(wb.missed.sum())}), spurious {int(wa.spurious.sum())} (base {int(wb.spurious.sum())})')
    print(f'   per-pair oracle (best of the two decodes for each annotated curve, base pairing): {so.mean():.4f} / {rew(so):.4f} = +{(so.mean()-sb.mean())*100:.2f} / +{(rew(so)-rew(sb))*100:.2f} | per-well oracle {np.maximum(sa.reindex(sb.index).fillna(0), sb).mean():.4f}')
    jb = j[both]; dF = jb.F_a - jb.F
    print(f'   pairs in both: {len(jb)} | alternative better by > 0.02: {(dF > 0.02).mean():.3f}, worse by > 0.02: {(dF < -0.02).mean():.3f} | sum of gains {dF[dF > 0].sum():.0f}, sum of losses {dF[dF < 0].sum():.0f} | pairs lost under the alternative: {int((~both).sum())}')
    t = jb.assign(dF=dF).groupby(pd.cut(jb.spk, [0, 1.05, 1.2, 1.5, 2, 3, 100])).agg(n=('F', 'size'), F_base=('F', 'mean'), F_alt=('F_a', 'mean'), prec_base=('prec', 'mean'), prec_alt=('prec_a', 'mean'), rec_base=('rec', 'mean'), rec_alt=('rec_a', 'mean'), gain=('dF', lambda s: float(s[s > 0].sum())), loss=('dF', lambda s: float(s[s < 0].sum())))
    print('   by annotated path per row:'); print(t.round(3).to_string())
    t = jb.assign(dF=dF).groupby(pd.cut(jb.pspk, [0, 1.2, 1.6, 2, 3, 5, 100])).agg(n=('F', 'size'), F_base=('F', 'mean'), F_alt=('F_a', 'mean'), gain=('dF', lambda s: float(s[s > 0].sum())), loss=('dF', lambda s: float(s[s < 0].sum())))
    print('   by PREDICTED path per row under the base decoder (known at test time):'); print(t.round(3).to_string())
