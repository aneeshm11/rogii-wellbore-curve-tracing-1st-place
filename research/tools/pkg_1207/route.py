"""Family-routed keep/drop scores for the test wells: a well whose (width, mode) family has NO held-out well (the second
stage never saw the family) but >= MIN_X wells among the extra training wells takes its scores from the model fitted on
held-out + extra wells; every other well keeps the production model's scores.
  python route.py <test_dir> <extra_table.parquet> [min_x=3]   (reads cands_s2.parquet + cands_s2x.parquet, writes cands_s2r.parquet)"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
T, X = sys.argv[1], sys.argv[2]; MIN_X = int(sys.argv[3]) if len(sys.argv) > 3 else 3
a = pd.read_parquet(f"{T}/cands_s2.parquet"); b = pd.read_parquet(f"{T}/cands_s2x.parquet", columns=["id", "ya", "k", "s2"]).rename(columns={"s2": "s2x"})
a = a.merge(b, on=["id", "ya", "k"], how="left"); assert a.s2x.notna().all()
W = data.wells_table().set_index("id"); te = data.test_table().set_index("id")
fb = W[W.part == "b12"].groupby(["mode", "W"]).size(); xi = pd.read_parquet(X, columns=["id"]).id.unique(); fx = W.loc[xi].groupby(["mode", "W"]).size()
ids = a.id.unique(); meta = te.loc[ids, ["mode", "W"]] if set(ids) <= set(te.index) else W.loc[ids, ["mode", "W"]]
route = {i: (int(fb.get((m, w), 0)) == 0 and int(fx.get((m, w), 0)) >= MIN_X) for i, m, w in zip(meta.index, meta["mode"], meta.W)}
r = a.id.map(route).values; a["s2_prod"] = a.s2; a["s2"] = np.where(r, a.s2x, a.s2)
a.to_parquet(f"{T}/cands_s2r.parquet")
ch = int(((a.s2 >= 0.35) != (a.s2_prod >= 0.35)).sum())
print(f"routed wells: {sum(route.values())} of {len(route)} ({pd.Series([meta.loc[i, 'mode'] for i, v in route.items() if v]).value_counts().to_dict()}) | keep/drop decisions changed: {ch} of {int(r.sum())} candidates in routed wells")
