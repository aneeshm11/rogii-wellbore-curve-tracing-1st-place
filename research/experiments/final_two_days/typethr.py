"""keep threshold by scan type on the 2,957 unseen wells (75 / 25 blend of the replay), paired against 0.35"""
import pandas as pd, numpy as np, sys, os; sys.path.insert(0, "/workspace/rogii/work")
from lib import data
E = "/workspace/scratch/fx/emux"; w = data.wells_table().set_index("id"); d = pd.concat([pd.read_parquet(f"{E}/{m}_mix75.parquet").join(pd.read_parquet(f"{E}/{m}_mix75_more.parquet")) for m in ("x06", "x09")]); d["md"] = d.index.map(w["mode"]); d["W"] = d.index.map(w.W); T = ["t30", "t40", "t45", "t50", "t55"]; al = w.groupby(["W", "mode"]).size(); d["fam"] = [int(al[(w.W[i], w["mode"][i])]) - 1 for i in d.index]
def line(nm, s): q = d[s]; print(f"{nm:26s} n {len(q):4d} at 0.35 {100 * q.t35.mean():.2f} |", " ".join(f"{t[1:]}: {100 * (q[t] - q.t35).mean():+.2f} +- {100 * (q[t] - q.t35).std() / len(q) ** .5:.2f}" for t in T))
line("all", d.t35.notna())
for m in ("bw", "pal", "rgb", "rgba"): line(m, d.md == m)
line("pal + bw", d.md.isin(["pal", "bw"])); line("pal + bw, narrow <= 1100", d.md.isin(["pal", "bw"]) & (d.W <= 1100)); line("rare layouts (<= 5)", d.fam <= 5); line("rgb / rgba, rare", (d.fam <= 5) & d.md.isin(["rgb", "rgba"])); line("rgb / rgba, common", (d.fam > 5) & d.md.isin(["rgb", "rgba"]))
