"""L2 lens: top-30 b12 wells by TEST-weighted loss with the ladder cause and documented root causes (research log)."""
import pandas as pd
O = '/workspace/scratch/diag/L2_lossmap/'
t = pd.read_csv(O + 'top_wells_testweighted.csv', index_col=0).head(30)
notes = {
 'fc78d0f2': 'GT misregistered: annotation = GR curve shifted down 26 px (irreducible)',
 'f8987ec5': 'annotator chose a faint near-straight line (F 0.99 candidate exists, score 0.009-0.027)',
 'f372c9fd': 'one curve annotated as 39 overlapping sections (chopped annotation)',
 'f7d05600': '3 coincident resistivity curves, annotator traced 1 (labels printed on scan), 3 kept',
 'fff8a87b': 'montage of 8 repeated panels, one curve annotated in one panel',
 'f2091ad8': 'mud log: only total gas of 8 gas curves annotated',
 'f9a358ef': 'dense palette log: unneeded curves kept',
 'fa9f6fd6': 'dense palette log: straight tension line not traced',
 'ff8cf893': 'dense palette log: third coincident strand missing / blocky curve',
 'fb4c2baf': 'GT not on ink (forum example; no rigid transform fits; irreducible)',
 'fee92755': 'GT on a 180-deg rotated, differently cropped image (irreducible)',
 'fab67445': 'GT page-wise drift (seamless frame, 5 px/page; irreducible in practice)'}
t['documented_root_cause'] = [notes.get(i, '(not viewed)') for i in t.index]
t['irreducible'] = t.index.isin(['fc78d0f2', 'fb4c2baf', 'fee92755', 'fab67445'])
t.to_csv(O + 'top30_annotated.csv')
print(t[['mode', 'fam', 'cell_n', 's', 'tw_loss', 'cause', 'documented_root_cause']].round(3).to_string())
print('top-30 test pts %.2f; irreducible among them %.2f; documented freak (non-irreducible) %.2f' % (t.tw_loss.sum(), t.tw_loss[t.irreducible].sum(), t.tw_loss[(~t.irreducible) & (t.documented_root_cause != '(not viewed)')].sum()))
