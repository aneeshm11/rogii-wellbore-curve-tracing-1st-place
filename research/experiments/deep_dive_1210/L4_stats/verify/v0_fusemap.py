"""map per-well fusion files (fuse/*.parquet) to submissions by their plain / reweighted held-out score"""
import sys, glob, os
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
W = data.wells_table(); b12 = W[W.part == "b12"].set_index("id")
P = {k: v for k, v in data.TEST_MODE_P.items() if k in set(b12["mode"])}; t_ = sum(P.values()); P = {k: v / t_ for k, v in P.items()}
ids = np.array(sorted(b12.index)); mode = b12.loc[ids, "mode"].values
rows = []
for f in sorted(glob.glob("/workspace/scratch/fuse/*.parquet")):
    d = pd.read_parquet(f)
    if "s" not in d.columns:
        rows.append((os.path.basename(f), "cols:" + ",".join(map(str, d.columns[:6])), np.nan, np.nan)); continue
    s = d["s"]
    if not set(ids) <= set(s.index):
        rows.append((os.path.basename(f), f"n={len(s)}", np.nan, np.nan)); continue
    x = s.reindex(ids).values
    rows.append((os.path.basename(f), len(s), x.mean(), sum(P[m] * x[mode == m].mean() for m in P)))
t = pd.DataFrame(rows, columns=["file", "n", "plain", "rew"])
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 300)
print(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
