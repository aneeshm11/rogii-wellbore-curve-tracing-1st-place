"""MISSED-CHECK (L2-F4/F6/F11): is misregistered / off-ink annotation concentrated in resolution-tagged TIFFs (tags 282/283/296)?
Uses eda/out/e06_agree.parquet (share of annotated points on ink, all labelled wells) and tiff/tags.parquet."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
a = pd.read_parquet("/workspace/rogii/work/eda/out/e06_agree.parquet")
print("e06 columns:", a.columns.tolist(), len(a))
g = pd.read_parquet("/workspace/scratch/tiff/tags.parquet").set_index("id")
w = data.wells_table().set_index("id")
a = a.drop(columns=["part", "mode"]).set_index("id").join(g[["has_res"]]).join(w[["part", "mode"]])
a = a[a.part.notna()]
print("labelled wells with agreement:", len(a), "| tagged share %.3f" % (a.has_res == 1).mean())
for thr in (0.3, 0.5, 0.7, 0.9):
    lo = a.agree < thr
    p_t = lo[a.has_res == 1].mean(); p_u = lo[a.has_res == 0].mean()
    print(f"agree < {thr}: {int(lo.sum()):4d} wells | rate tagged {p_t:.4f} ({int(lo[a.has_res == 1].sum())}/{int((a.has_res == 1).sum())}) | untagged {p_u:.4f} ({int(lo[a.has_res == 0].sum())}/{int((a.has_res == 0).sum())}) | ratio {p_t / max(p_u, 1e-9):.1f}")
# within mode
print("\nagree < 0.5 by mode x tag (rate, n)")
a["low"] = a.agree < 0.5
print(a.groupby(["mode", "has_res"]).low.agg(["mean", "sum", "size"]).round(4).to_string())
mis = ["fc78d0f2", "fb4c2baf", "fee92755", "fab67445"]
print("\nthe 4 b12 'misregistered' wells:", a.loc[[m for m in mis if m in a.index], ["agree", "has_res", "mode"]].to_dict("index"))
t = data.test_table().set_index("id").join(g[["has_res"]])
print("tagged share: b12 %.3f | b01-b11 %.3f | test %.3f" % ((a[a.part == "b12"].has_res == 1).mean(), (a[a.part != "b12"].has_res == 1).mean(), (t.has_res == 1).mean()))
