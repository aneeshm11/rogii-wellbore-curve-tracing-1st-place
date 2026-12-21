import sys, pandas as pd
X = "/workspace/scratch/fx"; r = {n: pd.concat([pd.read_parquet(f"{X}/q33_{n}.parquet"), pd.read_parquet(f"{X}/q8_{n}.parquet")]).v for n in sys.argv[1:]}; d = pd.DataFrame(r); print("means of", len(d), "scans:", d.mean().round(4).to_dict()); b = d[sys.argv[1]]
for n in sys.argv[2:]: q = d[n] - b; print(f"{n} against {sys.argv[1]}: {q.mean():+.4f} +- {q.std() / len(q) ** .5:.4f} | better {int((q > .002).sum())} worse {int((q < -.002).sum())} | worst {q.nsmallest(3).round(3).to_dict()} best {q.nlargest(3).round(3).to_dict()}")
