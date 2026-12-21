"""L2 lens: is the edge-window excess general? Wells with >= 6 scored windows, freak wells excluded; fused and d10."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L2_lossmap")
from common import *
pd.set_option("display.width", 250)
v = pd.read_parquet(f"{OUT}/perwell_b12_full2.parquet")
win = pd.read_parquet(f"{OUT}/win_f_annot.parquet")[["id", "ya", "iw", "nwin"]]
FREAK = ["fc78d0f2", "fee92755", "fb4c2baf", "fab67445", "f8987ec5", "f372c9fd", "f7d05600", "fff8a87b", "f2091ad8"]
for nm, path in (("fused", f"{OUT}/ladder_f/ladder_f_0.35.parquet"), ("d10", "/workspace/rogii/work/runs/merged/s13s_d10/val/ladder_s2_0.35.parquet")):
    lw = pd.read_parquet(path).drop(columns=["mode"])
    d = lw.merge(win, on=["id", "ya"]).merge(v[["w_test"]], left_on="id", right_index=True)
    d = d[(d.nwin >= 6) & ~d.id.isin(FREAK)].copy()
    d["wt"] = d.w_test / d.nwin; d["wp"] = 1.0 / d.nwin
    d["pos"] = np.where((d.iw == 0) | (d.iw == d.nwin - 1), "edge", np.where((d.iw == 1) | (d.iw == d.nwin - 2), "edge+1", "interior"))
    d["dec"] = d.selection - d.base; d["trc"] = d["sel+geo"] - d.selection; d["cov"] = d["sel+geo+cover"] - d["sel+geo"]; d["drop"] = d["+dropped"] - d.base; d["off"] = d["-off"] - d.base
    rows = []
    for p, x in d.groupby("pos"):
        r = dict(pos=p, windows=len(x), wells=x.id.nunique(), w_test=x.wt.sum(), w_plain=x.wp.sum())
        for c in ["dec", "trc", "cov", "drop", "off"]:
            r[c + "_rate"] = (x.wt * x[c]).sum() / x.wt.sum()
        r["loss_rate"] = (x.wt * (1 - x.base)).sum() / x.wt.sum(); r["loss_rate_plain"] = (x.wp * (1 - x.base)).sum() / x.wp.sum()
        rows.append(r)
    o = pd.DataFrame(rows).set_index("pos")
    inter = o.loc["interior"]
    o["excess_test_pts"] = (o.loss_rate - inter.loss_rate) * o.w_test * 100
    print(f"== {nm}: wells with >= 6 windows, 9 freak wells excluded ({d.id.nunique()} wells); rates = TEST-weighted loss per unit weight ==")
    print(o.round(4).to_string())
    # paired per well: edge-region loss rate minus the interior loss rate of the same well
    pw = d.groupby(["id", "pos"]).apply(lambda x: (1 - x.base).mean()).unstack()
    dd = (pw["edge"] - pw["interior"]).dropna(); dd1 = (pw["edge+1"] - pw["interior"]).dropna()
    print(f"  paired within well: edge - interior {dd.mean():+.4f} +- {dd.std() / np.sqrt(len(dd)):.4f} (n {len(dd)}, worse in {(dd > 0.01).mean():.0%});"
          f" edge+1 - interior {dd1.mean():+.4f} +- {dd1.std() / np.sqrt(len(dd1)):.4f}")
