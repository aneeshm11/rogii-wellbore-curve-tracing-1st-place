"""L8: how many curves does the annotator trace per scored window, per scan family (width, mode)?  From the cached curve
table of the TRAINING wells (b01-b11; y-range overlap of each annotated curve with each 1,600-row window, curves mostly in
the zone).  Validated on b12 against the exact label count (ng_win of the candidate table).  Output: famcount.parquet
(per family: training wells, mean annotated curves per scored window) and ann_pw_b12.parquet (approximate vs exact)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
OUT = "/workspace/scratch/diag/L8_testside"
c = pd.read_parquet("/workspace/rogii/work/ann/curves.parquet")
w = data.wells_table().set_index("id")
c = c[c.frac_in_zone >= 0.5]
rows = []
for wid, g in c.groupby("id"):
    H = int(w.loc[wid, "H"]); ya = np.arange(0, H, 1600)
    ov = np.minimum(g.ymax.values[None, :], ya[:, None] + 1600) - np.maximum(g.ymin.values[None, :], ya[:, None])
    n = (ov >= 50).sum(1)
    sc = n[n > 0]
    rows.append((wid, w.loc[wid, "part"], int(w.loc[wid, "W"]), w.loc[wid, "mode"], float(sc.mean()) if len(sc) else np.nan, int(len(sc)), len(ya)))
a = pd.DataFrame(rows, columns=["id", "part", "W", "mode", "ann_pw", "nwin_sc", "nwin"]).set_index("id")
sv = pd.read_parquet(f"{OUT}/wellstats_val.parquet")
b = a[a.part == "b12"].join(sv[["lab_ann_pw", "lab_nwin_sc"]], how="inner")
print(f"b12 check: approx annotated curves per scored window vs exact: corr {b[['ann_pw', 'lab_ann_pw']].corr().iloc[0, 1]:.3f} | mean {b.ann_pw.mean():.3f} vs {b.lab_ann_pw.mean():.3f} "
      f"| median abs diff {np.median(np.abs(b.ann_pw - b.lab_ann_pw)):.3f} | scored windows corr {b[['nwin_sc', 'lab_nwin_sc']].corr().iloc[0, 1]:.3f}")
tr = a[a.part != "b12"]
fam = tr.groupby(["W", "mode"]).agg(n_tr=("ann_pw", "size"), ann_pw_fam=("ann_pw", "mean"), ann_pw_fam_med=("ann_pw", "median"), ann_pw_fam_sd=("ann_pw", "std"),
                                     sc_share_fam=("nwin_sc", "sum"))
fam["sc_share_fam"] = fam.sc_share_fam / tr.groupby(["W", "mode"]).nwin.sum()
fam.reset_index().to_parquet(f"{OUT}/famcount.parquet"); a.to_parquet(f"{OUT}/ann_pw_all.parquet")
print(f"{len(fam)} training families; wells per family median {fam.n_tr.median():.0f}")
