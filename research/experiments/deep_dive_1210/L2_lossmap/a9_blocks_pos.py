"""L2 lens: ladder blocks (decisions / tracing / coverage) per window position and per n_g bin on the TEST-weighted
scale; and the test-weighted blocks without the 4 misregistered wells (irreducible for every team)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L2_lossmap")
from common import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
v = pd.read_parquet(f"{OUT}/perwell_b12_full2.parquet")
lw = pd.read_parquet(f"{OUT}/ladder_f/ladder_f_0.35.parquet").drop(columns=["mode"])
win = pd.read_parquet(f"{OUT}/win_f_annot.parquet")[["id", "ya", "iw", "nwin", "pos", "ng_bin", "score"]]
d = lw.merge(win, on=["id", "ya"], how="inner").merge(v[["w_test", "mode", "fam_n"]], left_on="id", right_index=True)
assert len(d) == len(lw), (len(d), len(lw))
d["wt"] = d.w_test / d.nwin
d["dec"] = d.selection - d.base; d["trc"] = d["sel+geo"] - d.selection; d["cov"] = d["sel+geo+cover"] - d["sel+geo"]
for k in ["-xleak", "-off", "-dup", "-partial", "+dropped"]:
    d["g" + k] = d[k] - d.base
d["edge"] = np.where(d.nwin <= 2, "short", np.where((d.iw == 0) | (d.iw == d.nwin - 1), "edge", np.where((d.iw == 1) | (d.iw == d.nwin - 2), "edge+1", "interior")))
MIS = ["fc78d0f2", "fee92755", "fb4c2baf", "fab67445"]
def T(df, key):
    g = df.groupby(key, observed=True)
    o = pd.DataFrame({"windows": g.size(), "test_w": g.wt.sum(), "loss": g.apply(lambda x: (x.wt * (1 - x.base)).sum() * 100)})
    for c_ in ["dec", "trc", "cov", "g+dropped", "g-off", "g-xleak", "g-partial", "g-dup"]:
        o[c_] = g.apply(lambda x: (x.wt * x[c_]).sum() * 100)
    o["loss_rate"] = o.loss / o.test_w / 100
    o.loc["TOTAL"] = o.sum(numeric_only=True); o.loc["TOTAL", "loss_rate"] = o.loc["TOTAL", "loss"] / o.loc["TOTAL", "test_w"] / 100
    return o
print("== TEST-weighted ladder blocks by window position (all wells) =="); print(T(d, "edge").round(3).to_string())
dd = d[~d.id.isin(MIS)]
print("\n== same, without the 4 misregistered wells (weights not renormalised) =="); print(T(dd, "edge").round(3).to_string())
print("\n== TEST-weighted ladder blocks by n_g bin (without the 4 misregistered wells) =="); print(T(dd, "ng_bin").round(3).to_string())
d["fam2"] = np.where(d.fam_n < 20, "unfam", "fam")
print("\n== TEST-weighted ladder blocks by mode x fam (without the 4 misregistered wells) =="); print(T(dd.assign(fam2=np.where(dd.fam_n < 20, "unfam", "fam")), ["mode", "fam2"]).round(3).to_string())
