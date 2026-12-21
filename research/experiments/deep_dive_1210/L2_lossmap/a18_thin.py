"""L2 lens: share of the predicted test loss resting on (mode x fam) cells with < 10 b12 wells."""
import pandas as pd
O = '/workspace/scratch/diag/L2_lossmap/'
r = pd.read_parquet(O + 'test_cells_fam5.parquet')
thin = r.n_b12_used < 10
print('cells with < 10 b12 wells used:', int(thin.sum()), 'of', len(r), '| b12 wells in them:', int(r.n_b12_used[thin & (r.src=='cell')].sum()), '(+ borrowed)')
print('test share in thin cells: %.3f | predicted test loss in thin cells: %.3f of %.3f pts (%.1f%%)' % (r.test[thin].sum()/1000, r.test_loss_pts[thin].sum(), r.test_loss_pts.sum(), 100*r.test_loss_pts[thin].sum()/r.test_loss_pts.sum()))
v = pd.read_parquet(O + 'perwell_b12_full2.parquet')
x = v[v.cell_n < 10]
k = ['fc78d0f2', 'f7d05600', 'f8987ec5']
print('b12 wells in thin cells:', len(x), '| their test-weighted loss pts: %.3f | of which fc78d0f2 + f7d05600 + f8987ec5: %.3f' % ((x.w_test*x.loss).sum()*100, (v.loc[k,'w_test']*v.loc[k,'loss']).sum()*100))
