"""L2 lens: single-curve windows (n_g = 1) by what went wrong, and count error n_pred - n_annot, TEST-weighted."""
import pandas as pd, numpy as np
O = '/workspace/scratch/diag/L2_lossmap/'
v = pd.read_parquet(O + 'perwell_b12_full2.parquet')
win = pd.read_parquet(O + 'win_f_annot.parquet').merge(v[['w_test']], left_on='id', right_index=True)
lw = pd.read_parquet(O + 'ladder_f/ladder_f_0.35.parquet')
win = win.merge(lw[['id','ya','n_e','fp_xleak','fp_off','fp_dup','fp_partial','fn_dropped','fn_nocand','selection','base']].rename(columns={'base':'L_base'}), on=['id','ya'], how='left')
win['wt'] = win.w_test / win.nwin
TOT = (win.wt*(1-win.score)).sum()*100
def lab(r):
    if r.n_p == 0: return '0 pred: ' + ('no cand' if r.fn_nocand>0 else 'dropped' if r.fn_dropped>0 else 'other')
    if r.pairs == 1 and r.n_p == 1: return '1 pred, paired'
    if r.pairs == 0 and r.n_p == 1: return '1 pred, WRONG curve' + (' (annot has no cand)' if r.fn_nocand>0 else ' (annot cand dropped)' if r.fn_dropped>0 else '')
    if r.pairs == 1: return '2+ pred, one paired'
    return '2+ pred, none paired'
w1 = win[win.n_g == 1].copy(); w1['cat'] = w1.apply(lab, axis=1)
g = w1.groupby('cat')
o = pd.DataFrame({'windows': g.size(), 'wells': g.id.nunique(), 'test_w': g.wt.sum(), 'mean_S': g.score.mean(), 'test_loss_pts': g.apply(lambda x: (x.wt*(1-x.score)).sum()*100)})
o['share_of_all_test_loss'] = o.test_loss_pts / TOT
print('single-curve windows (n_g = 1), TEST-weighted; total test loss', round(TOT,3)); print(o.sort_values('test_loss_pts', ascending=False).round(4).to_string())
x = w1.assign(tl=w1.wt*(1-w1.score)*100).groupby('id').tl.sum().sort_values(ascending=False)
print('single-curve window loss: top-5 wells hold', round(x.head(5).sum(),3), 'of', round(x.sum(),3), 'pts:', x.head(8).round(3).to_dict())
print('excluding the 5 zero wells:', round(x.drop(['fc78d0f2','f8987ec5','fff8a87b','fb4c2baf','fee92755'], errors='ignore').sum(),3))
win['cerr'] = (win.n_p - win.n_g).clip(-3, 3)
g = win.groupby('cerr')
o = pd.DataFrame({'windows': g.size(), 'test_w': g.wt.sum(), 'mean_S': g.score.mean(), 'test_loss_pts': g.apply(lambda x: (x.wt*(1-x.score)).sum()*100)})
print(); print('count error n_pred - n_annot (clipped +-3), TEST-weighted'); print(o.round(4).to_string())
print('windows with the right count but a wrong pairing (pairs < n_g):', int(((win.n_p==win.n_g)&(win.pairs<win.n_g)).sum()), 'test pts', round((win.wt*(1-win.score))[(win.n_p==win.n_g)&(win.pairs<win.n_g)].sum()*100,3))
