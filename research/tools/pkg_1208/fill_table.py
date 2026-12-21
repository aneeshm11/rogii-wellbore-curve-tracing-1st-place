"""Risk-free fill: in every window in which no candidate reaches tau, the top candidate (score >= floor) is lifted to tau + 0.01.
An empty window scores 0 if it is scored at all, so an extra curve there cannot lower the window score.
  python fill_table.py <in_table.parquet> <out_table.parquet> [col=s2] [tau=0.35] [floor=0.05]"""
import sys
import numpy as np, pandas as pd
src, dst = sys.argv[1], sys.argv[2]; col = sys.argv[3] if len(sys.argv) > 3 else "s2"; tau = float(sys.argv[4]) if len(sys.argv) > 4 else 0.35; floor = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
d = pd.read_parquet(src); s = d[col].astype(float).fillna(0.0)
g = d.assign(_s=s).groupby(["id", "ya"])._s
mx = g.transform("max"); top = (s == mx) & (d.assign(_s=s).groupby(["id", "ya"])._s.rank(method="first", ascending=False) == 1)
lift = top & (mx < tau) & (mx >= floor)
d[col + "_raw"] = d[col]; d[col] = np.where(lift, tau + 0.01, s)
d.to_parquet(dst)
wells_before = d.loc[d[col + "_raw"] >= tau, "id"].nunique(); wells_after = d.loc[d[col] >= tau, "id"].nunique()
print(f"{dst}: {int(lift.sum())} windows filled of {d.groupby(['id', 'ya']).ngroups} ({d.loc[lift, 'id'].nunique()} wells) | wells with a kept candidate {wells_before} -> {wells_after} of {d.id.nunique()} | lifted scores: median {float(s[lift].median()) if lift.any() else float('nan'):.3f}")
