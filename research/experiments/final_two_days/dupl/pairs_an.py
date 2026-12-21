import sys; sys.path.insert(0, "/workspace/rogii/work")
import pandas as pd, numpy as np
from lib import data
L = "/workspace/scratch/fx/dupl"; p = pd.concat([pd.read_parquet(f"{L}/pairs_{i}.parquet") for i in range(3)], ignore_index=True); S = pd.read_parquet(f"{L}/sector_wells.parquet")
h = p.groupby("id").e1.max(); print("share of rows within 1 px for the closest pair, histogram:", np.histogram(h, bins=[0, .3, .5, .6, .7, .8, .9, .95, .99, 1.01])[0].tolist()); S["best"] = h; S["exact"] = S.best >= .9; S["kk"] = S.k.round(); print(pd.crosstab(S.kk, S.exact)); print("exact by part", S[S.exact].groupby("part").size().to_dict(), "of", S.groupby("part").size().to_dict())
w = data.wells_table().set_index("id"); S = S.join(w[["H", "W", "C", "dtype", "compr", "photo", "rps", "fsize", "npages", "mode"]], rsuffix="_")
for c in ("mode", "compr", "photo", "rps", "npages", "C"): print(S.groupby(c).agg(n=("kk", "size"), k8=("kk", lambda s: (s == 8).mean()), exact=("exact", "mean")).round(3).sort_values("n", ascending=False).head(6).to_string())
S.to_parquet(f"{L}/sector_wells2.parquet")
