import sys, pandas as pd
R = "/workspace/scratch/g1/res"; f = lambda t: pd.read_parquet(f"{R}/{t}.parquet")["s"]; ref = f(sys.argv[1])
for t in sys.argv[2:]: d = (f(t) - ref) * 100; o = d.sort_values(); print(f"{t:12s} {f(t).mean():.4f} | against {sys.argv[1]}: {d.mean():+.4f} +- {d.std() / len(d) ** .5:.4f} pt | without 2 best {(d.sum() - o.iloc[-2:].sum()) / len(d):+.4f} | better {int((d > .005).sum())} worse {int((d < -.005).sum())} | worst {o.iloc[0]:.2f} best {o.iloc[-1]:.2f}")
