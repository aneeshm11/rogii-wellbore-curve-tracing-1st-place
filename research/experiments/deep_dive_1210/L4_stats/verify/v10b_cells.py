"""Implied level of submission 15 on the TEST composition under different post-stratifications of b12:
mode; mode x familiarity (>= 20 training wells of the same width+mode); mode x has_res (TIFF resolution tag);
mode x fam x has_res. Cells missing in b12 fall back to the mode mean. Plus the exact value of the worst-well maxima."""
import sys, glob, os
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
W = data.wells_table(); tr = W[W.part != "b12"]; cnt = tr.groupby(["W", "mode"]).size()
b12 = W[W.part == "b12"].set_index("id").copy(); te = data.test_table().set_index("id").copy()
T = pd.read_parquet("/workspace/scratch/tiff/tags.parquet").set_index("id")
for d in (b12, te):
    d["fam"] = [int(cnt.get((a, b), 0)) for a, b in zip(d.W, d["mode"])]; d["unf"] = np.where(d.fam < 20, "u", "f")
    d["res"] = np.where(T.has_res.reindex(d.index).values == 1, "r", "n")
te = te[te["mode"] != "gray"]
s = pd.read_parquet("/workspace/scratch/dec/best15_f_0.35.parquet")["s"].reindex(b12.index)
b12["s"] = s
def post(keys):
    g = b12.groupby(keys)["s"].mean(); share = te.groupby(keys).size() / len(te)
    mm = b12.groupby("mode")["s"].mean(); tot = 0.0; miss = 0.0
    for k, p in share.items():
        if k in g.index: tot += p * g[k]
        else: tot += p * mm[k[0] if isinstance(k, tuple) else k]; miss += p
    return tot, miss
for keys in (["mode"], ["mode", "unf"], ["mode", "res"], ["mode", "unf", "res"]):
    v, miss = post(keys)
    print(f"post-stratified by {'x'.join(keys):16s}: {v:.4f}  (test share in cells empty in b12: {100*miss:.1f} %)")
print("\ncross-tab has_res x familiarity (share of wells):")
print("b12 :", pd.crosstab(b12.res, b12.unf, normalize=True).round(3).to_dict())
print("test:", pd.crosstab(te.res, te.unf, normalize=True).round(3).to_dict())
print("b12 mean score by res x unf:", b12.groupby(["res", "unf"]).s.agg(["count", "mean"]).round(4).to_dict())
