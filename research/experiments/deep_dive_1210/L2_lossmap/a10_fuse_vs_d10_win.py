"""L2 lens: what did fusion + bundle work change? d10 vs fused ladder per window class (n_g bin), TEST-weighted pts."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L2_lossmap")
from common import *
pd.set_option("display.width", 250)
v = pd.read_parquet(f"{OUT}/perwell_b12_full2.parquet")
win = pd.read_parquet(f"{OUT}/win_f_annot.parquet")[["id", "ya", "nwin", "ng_bin"]]
K = ["base", "selection", "geometry", "sel+geo", "sel+geo+cover"]
lf = pd.read_parquet(f"{OUT}/ladder_f/ladder_f_0.35.parquet")[["id", "ya"] + K]
ld = pd.read_parquet("/workspace/rogii/work/runs/merged/s13s_d10/val/ladder_s2_0.35.parquet")[["id", "ya"] + K]
d = lf.merge(ld, on=["id", "ya"], suffixes=("_f", "_d")).merge(win, on=["id", "ya"]).merge(v[["w_test"]], left_on="id", right_index=True)
print("windows matched", len(d))
d["wt"] = d.w_test / d.nwin
for s in ("_f", "_d"):
    d["dec" + s] = d["selection" + s] - d["base" + s]; d["trc" + s] = d["geometry" + s] - d["base" + s]; d["cov" + s] = d["sel+geo+cover" + s] - d["sel+geo" + s]
g = d.groupby("ng_bin", observed=True)
o = pd.DataFrame({"test_w": g.wt.sum()})
for c in ["base", "dec", "trc", "cov"]:
    o["d_" + c] = g.apply(lambda x: (x.wt * (x[c + "_f"] - x[c + "_d"])).sum() * 100)
o.loc["TOTAL"] = o.sum()
print("fused - d10, TEST-weighted pts (d_base > 0 = fused better; d_dec/d_trc/d_cov < 0 = that gap shrank):")
print(o.round(3).to_string())
