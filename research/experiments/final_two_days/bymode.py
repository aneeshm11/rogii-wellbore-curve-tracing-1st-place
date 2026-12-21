"""paired comparison of per-well score tables by scan type.  bymode.py <label> <table a> <table b> [more pairs a b ...]  (tables of several batches of one comparison are pooled)"""
import sys, pandas as pd, numpy as np; sys.path.insert(0, "/workspace/rogii/work")
from lib import data
w = data.wells_table().set_index("id"); t = data.test_table(); tm = t["mode"].value_counts(normalize=True); bad = set(open("/workspace/scratch/fx/misplaced.txt").read().split()); a = sys.argv[2:]
D = [pd.concat([pd.read_parquet(x), pd.read_parquet(y)], axis=1, keys=["a", "b"]).dropna() for x, y in zip(a[::2], a[1::2])]
for c in ("t35", "t40"):
    d = pd.concat([pd.DataFrame({"a": x["a"][c], "b": x["b"][c]}) for x in D]); d = d[~d.index.isin(bad)]; d["md"] = d.index.map(w["mode"]); d["x"] = 100 * (d.b - d.a); g = d.groupby("md").x.agg(["size", "mean", "std"]); g["se"] = g["std"] / g["size"] ** .5; m = d.groupby("md")[["a", "b"]].mean(); k = [i for i in g.index if i in tm.index and g["size"][i] > 5]; W = tm[k] / tm[k].sum()
    print(f"{sys.argv[1]} {c} | all {len(d)} wells {100 * d.a.mean():.2f} -> {100 * d.b.mean():.2f}: {d.x.mean():+.3f} +- {d.x.std() / len(d) ** .5:.3f} | " + " | ".join(f"{i} {int(g['size'][i])}: {100 * m.a[i]:.1f} -> {100 * m.b[i]:.1f} ({g['mean'][i]:+.2f} +- {g.se[i]:.2f})" for i in k) + f" | at the test's mix {float((W * g['mean'][k]).sum()):+.3f} +- {float(((W * g.se[k]) ** 2).sum() ** .5):.3f}")
