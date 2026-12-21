"""Paired held-out comparison of variant tags against a reference tag (per-well scores from g1/res):
  paired.py <ref tag> <tag> [<tag> ...]   -> mean difference in points with SE, plain and test-mode reweighted, by mode and familiarity,
  wells better / worse, and the split halves."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
R = "/workspace/scratch/g1/res"
wt = data.wells_table(); b = wt[wt.part == "b12"].set_index("id"); tr = wt[wt.part != "b12"]
famc = tr.groupby(["W", "mode"]).size().to_dict()
b["unf"] = [famc.get((w, m), 0) < 20 for w, m in zip(b.W, b["mode"])]
te = data.test_table()["mode"].value_counts(normalize=True)
ref = pd.read_parquet(f"{R}/{sys.argv[1]}.parquet").s
for tag in sys.argv[2:]:
    s = pd.read_parquet(f"{R}/{tag}.parquet").s
    ids = ref.index.intersection(s.index); d = (s[ids] - ref[ids]) * 100; m = b.loc[ids, "mode"]; vb = m.value_counts(normalize=True)
    w = m.map(lambda x: te.get(x, 0) / vb[x]).values; w = w / w.mean()
    rew = float(np.average(d, weights=w)); se_r = float(np.sqrt(np.sum((w * (d - rew)) ** 2)) / len(d))
    h = np.arange(len(d)) % 2 == 0
    bym = " ".join(f"{k}:{d[m == k].mean():+.2f}" for k in ("bw", "pal", "rgb", "rgba"))
    u = b.loc[ids, "unf"].values
    print(f"{tag:22} n {len(d)} | plain {d.mean():+.3f} +- {d.std() / np.sqrt(len(d)):.3f} | rew {rew:+.3f} +- {se_r:.3f} | halves {d[h].mean():+.3f} / {d[~h].mean():+.3f} | "
          f"better {int((d > 1e-7).sum())} worse {int((d < -1e-7).sum())} | {bym} | unfamiliar {d[u].mean():+.3f} familiar {d[~u].mean():+.3f}")
