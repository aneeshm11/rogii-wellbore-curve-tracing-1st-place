import os; os.environ["RF_REP2"] = "0.7"
import sys, json, glob; sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work")
import pandas as pd, numpy as np, repfix
from lib import data
X = "/workspace/scratch/fx"; d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{X}/census_x09_*.parquet"))]).set_index("id"); R = repfix.load(); e = json.load(open("/workspace/scratch/dup/rep_exact_train.json")); w = data.wells_table().set_index("id"); d["rep"] = [i in R for i in d.index]; d["ex"] = [i in e for i in d.index]; d["part"] = w.part.reindex(d.index)
print(list(d.columns)); print(len(d), "wells mean S", round(d.S.mean(), 4), "| repeated", int(d.rep.sum()), round(d[d.rep].S.mean(), 3), "| exact copies beyond the rule", int((d.ex & ~d.rep).sum()), round(d[d.ex & ~d.rep].S.mean(), 3), "| others", round(d[~d.rep & ~d.ex].S.mean(), 4)); print(d[d.ex & ~d.rep].S.round(3).to_dict())
l = 1 - d.S; q = l.sort_values(ascending=False); print("share of the total loss in the worst 1 / 2 / 5 / 10 / 20 % of the wells:", [round(q.iloc[:int(len(q) * f)].sum() / q.sum(), 3) for f in (.01, .02, .05, .1, .2)])
b = d[~d.rep & ~d.ex].sort_values("S"); print("below .5 / .6 / .7 / .8:", [int((b.S < t).sum()) for t in (.5, .6, .7, .8)], "loss share", [round((1 - b[b.S < t].S).sum() / l.sum(), 3) for t in (.5, .6, .7, .8)]); pd.set_option("display.width", 250); print(b.head(48).round(3).to_string())
