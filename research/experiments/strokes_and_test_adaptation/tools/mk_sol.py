"""Solution parquet (id, curves, zone, Usage) for a labelled well set: mk_sol.py <ids parquet> <out parquet>"""
import sys, glob, time
import pandas as pd
t0 = time.time()
ids = set(pd.read_parquet(sys.argv[1]).id.astype(str))
sol = []
for f in sorted(glob.glob("/workspace/rogii/data/train_curves_b*.csv")):
    d = pd.read_csv(f, dtype={"id": str})
    sol.append(d[d.id.isin(ids)][["id", "curves", "zone"]])
sol = pd.concat(sol).drop_duplicates("id").reset_index(drop=True); sol["Usage"] = "Public"
sol.to_parquet(sys.argv[2])
print(len(sol), "wells", f"{time.time() - t0:.0f}s", flush=True)
