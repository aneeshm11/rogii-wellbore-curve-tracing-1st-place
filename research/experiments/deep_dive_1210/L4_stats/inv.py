"""L4: inventory of per-well held-out score files in /workspace/scratch/dec (n wells, plain, reweighted)."""
import sys, os, glob
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
w = data.wells_table().set_index("id")
b12 = w[w.part == "b12"]
P = data.TEST_MODE_P
rows = []
for f in sorted(glob.glob("/workspace/scratch/dec/*.parquet")):
    s = pd.read_parquet(f).s.dropna()
    m = w["mode"].reindex(s.index)
    by = s.groupby(m).mean()
    rew = sum(P[k] * by[k] for k in by.index) / sum(P[k] for k in by.index)
    rows.append(dict(tag=os.path.basename(f).replace(".parquet", ""), n=len(s), inb12=int(s.index.isin(b12.index).sum()),
                     plain=s.mean(), rew=rew, mtime=os.path.getmtime(f)))
d = pd.DataFrame(rows)
d["mtime"] = pd.to_datetime(d.mtime, unit="s").dt.strftime("%m-%d %H:%M")
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 400)
print(b12["mode"].value_counts().to_dict(), len(b12))
print(d.sort_values("mtime").to_string(index=False, float_format=lambda x: f"{x:.4f}"))
d.to_csv("/workspace/scratch/diag/L4_stats/inventory.csv", index=False)
