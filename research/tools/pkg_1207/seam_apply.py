"""Apply a fitted seam classifier to the gap events of wells without labels (test) and write the cut file.
  bash cpu.sh 4 seam_apply.py <events.parquet> <model.txt> <cuts_out.parquet>"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
src, model, dst = sys.argv[1], sys.argv[2], sys.argv[3]
d = pd.read_parquet(src); d = d[d.ya >= 0].reset_index(drop=True); d['share'] = d.n_share / d.n_span.clip(lower=1)
FE = ['gap', 'dx', 'n_kept', 'n_span', 'n_share', 'share', 'up', 'dn', 'ink_min', 'ink_mean', 'blank', 'dark_max', 'dark_rows', 'dark_max_ctx']
d['p'] = lgb.Booster(model_file=model).predict(d[FE])
c = pd.DataFrame({'id': d.id, 'y': d.ya + d.ra + d.rb + 0.5, 'x0': d.x - d.dx - 12, 'x1': d.x + d.dx + 12, 'score': d.p}); c.to_parquet(dst)
print(f"{d.id.nunique()} wells, {len(d)} gap events | p >= 0.9: {int((d.p >= 0.9).sum())} in {d[d.p >= 0.9].id.nunique()} wells | p >= 0.5: {int((d.p >= 0.5).sum())}")
