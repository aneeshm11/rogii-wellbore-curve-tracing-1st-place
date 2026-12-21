"""new against submitted keep decisions on the test scans (fused tables with geometry): curves kept per window and well, by scan type; the wells with the largest changes.
  testdiff.py <new s52 mtest dir> <new s24 mtest dir> [out parquet]"""
import sys, numpy as np, pandas as pd; sys.path.insert(0, "/workspace/rogii/work")
from lib import data
F = "/workspace/scratch/fs"; N52, N24 = sys.argv[1:3]; t = data.test_table().set_index("id"); bw = set(t.index[t["mode"] == "bw"])
def load(d52, d24):
    a = pd.read_parquet(f"{d52}/fusedf.parquet", columns=["id", "ya", "k", "f"]); b = pd.read_parquet(f"{d24}/fusedf.parquet", columns=["id", "ya", "k", "f"]); return pd.concat([a[~a.id.isin(bw)], b[b.id.isin(bw)]])
o, n = load(f"{F}/s52a_1_t/mtest/d", f"{F}/s24_fuse5g/mtest/d"), load(N52, N24); TAU = .35
def per(x): k = x[x.f >= TAU]; w = x.groupby("id").ya.nunique(); return k.groupby("id").size().reindex(t.index).fillna(0) / w.reindex(t.index), x.assign(e=np.minimum(x.f, 1 - x.f)).groupby("id").e.sum() / w
a, ea = per(o); b, eb = per(n); d = pd.DataFrame({"old": a, "new": b, "mode": t["mode"], "W": t.W, "H": t.H}); d["diff"] = d.new - d.old
print("kept curves per window: submitted", round(float(d.old.mean()), 3), "new", round(float(d.new.mean()), 3)); print(d.groupby("mode")[["old", "new"]].mean().round(3).assign(n=d.groupby("mode").size(), changed=d.groupby("mode")["diff"].apply(lambda v: float((v.abs() > .1).mean())).round(3)).to_string())
print("wells whose curve count changes by more than 0.1 / 0.25 / 0.5 / 1 per window:", [int((d["diff"].abs() > x).sum()) for x in (.1, .25, .5, 1)], "| fewer", int((d["diff"] < -.1).sum()), "more", int((d["diff"] > .1).sum())); print(d.reindex(d["diff"].abs().sort_values(ascending=False).index).head(16).round(2).to_string())
if len(sys.argv) > 3: d.to_parquet(sys.argv[3])
