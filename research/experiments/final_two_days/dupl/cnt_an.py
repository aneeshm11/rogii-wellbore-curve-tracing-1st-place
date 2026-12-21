import pandas as pd, numpy as np
d = pd.read_parquet("/workspace/scratch/fx/dupl/cnt.parquet"); nw = d.groupby("id").ya.nunique(); d["nw"] = d.id.map(nw)
a = d[(d.x0.between(740, 800)) & (d.x1.between(1080, 1130))]; print(a.id.nunique(), "wells with the 760-1110 track,", len(a), "windows"); print("annotated count (rows) vs kept count (columns)"); print(pd.crosstab(a.kg, a.kp).to_string())
g = a.groupby("id").agg(nw=("ya", "size"), kg=("kg", "median"), kp=("kp", "median"), miss=("miss", "mean"), spur=("spur", "mean")).sort_values("miss", ascending=False); print(g.head(16).round(2).to_string()); print(g.sort_values("spur", ascending=False).head(10).round(2).to_string())
