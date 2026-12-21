"""Out-of-fold seam classifier on the gap events (grouped by well) + precision / recall table."""
import sys, os, numpy as np, pandas as pd, lightgbm as lgb
SRC = sys.argv[1]; DST = sys.argv[2]; MODEL = sys.argv[3] if len(sys.argv) > 3 else None
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
d = pd.read_parquet(SRC); d = d[d.ya >= 0].reset_index(drop=True)
d['share'] = d.n_share / d.n_span.clip(lower=1); d['y'] = (d.label == 1).astype(int)
FE = ['gap', 'dx', 'n_kept', 'n_span', 'n_share', 'share', 'up', 'dn', 'ink_min', 'ink_mean', 'blank', 'dark_max', 'dark_rows', 'dark_max_ctx']
tr = d[d.label >= 0]; oof = np.zeros(len(d))
for a, b in GroupKFold(n_splits=5).split(d, d.y, d.id):
    a2 = np.intersect1d(a, tr.index.values)
    m = lgb.LGBMClassifier(n_estimators=300, num_leaves=15, min_child_samples=20, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=8).fit(d.loc[a2, FE], d.loc[a2, 'y'])
    oof[b] = m.predict_proba(d.loc[b, FE])[:, 1]
d['p'] = oof; t = d[d.label >= 0]
print('events', len(d), '| labelled', len(t), '| seams', int(t.y.sum()), '| AUC %.4f | average precision %.3f' % (roc_auc_score(t.y, t.p), average_precision_score(t.y, t.p)))
for thr in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95):
    k = t[t.p >= thr]; print(f'  p >= {thr}: flagged {len(k)} | seams among them {int(k.y.sum())} (precision {k.y.mean() if len(k) else 0:.2f}, recall {k.y.sum() / t.y.sum():.2f}) | flagged among the events without a matched side: {int(((d.label < 0) & (d.p >= thr)).sum())}')
imp = pd.Series(m.booster_.feature_importance('gain'), index=FE).sort_values(ascending=False); print('top features:', (imp / imp.sum()).round(3).head(8).to_dict())
d.to_parquet(DST)
c = pd.DataFrame({'id': d.id, 'y': d.ya + d.ra + d.rb + 0.5, 'x0': d.x - d.dx - 12, 'x1': d.x + d.dx + 12, 'score': d.p, 'label': d.label}); c.to_parquet(DST.replace('.parquet', '_cuts.parquet'))
if MODEL:                                    # final model on every labelled event, for wells without labels (test)
    mf = lgb.LGBMClassifier(n_estimators=300, num_leaves=15, min_child_samples=20, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=8).fit(tr[FE], tr['y'])
    mf.booster_.save_model(MODEL); print('final model on', len(tr), 'events ->', MODEL)
