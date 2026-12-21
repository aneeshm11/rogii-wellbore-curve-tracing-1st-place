import pandas as pd, numpy as np
from collections import Counter
L = "/workspace/scratch/fx/dupl"; s = pd.concat([pd.read_parquet(f"{L}/sig_{i}.parquet") for i in range(3)], ignore_index=True); s = s[(s.c >= 0) & (s.alone >= 40)].copy(); S = pd.read_parquet(f"{L}/sector_wells3.parquet")
N = ["black", "red", "green", "blue", "yellow", "cyan", "magenta"]; s["col"] = s[N].idxmax(axis=1); s["gap"] = s.white + s.grey; s["dash"] = (s.gap > .15) & (s[N].max(axis=1) < .86); s["sg"] = s.col.str[:3] + np.where(s.dash, "-", "|")
# the first section only: pieces that overlap in depth -> use pairs table to know the section; simple proxy: the K longest-alone curves
B = S[(S["style"] == "B green solid") & S.kk.isin([7, 8])]; P = pd.concat([pd.read_parquet(f"{L}/pairs_{i}.parquet") for i in range(3)], ignore_index=True)
P = P[P.id.isin(B.index)]; tw = P[P.e1 >= .9]
m = s.merge(S[["kk", "exact", "style"]], left_on="id", right_index=True); m = m[m["style"] == "B green solid"]
# which signature is doubled
sg = s.set_index(["id", "c"]).sg; d = Counter()
for r in tw.itertuples():
    a, b = sg.get((r.id, r.i)), sg.get((r.id, r.j)); d[(int(B.kk[r.id]), a, b)] += 1
print("doubled signatures (K, style, style):", d.most_common(14))
for (k, e), g in m.groupby(["kk", "exact"]):
    c = g.groupby("id").sg.value_counts().unstack(fill_value=0); nsec = g.groupby("id").size() / k
    r = c.div(nsec.clip(lower=1).round(), axis=0); print(f"K {k} exact {e}: {len(c)} wells | mean curves per section by style:", r.mean().round(2).to_dict())
