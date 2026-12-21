"""VERIFY robustness of the ladder decomposition (light): per-well oracle gains in the scanned cells - is the keep/drop
(selection, +dropped) part of the scanned deficit carried by one or two wells?  Leave-top-wells-out recomputation."""
import numpy as np, pandas as pd
A = "/workspace/scratch/diag/L8_testside"
sv = pd.read_parquet(f"{A}/wellstats_val.parquet")
d = pd.read_parquet("/workspace/scratch/diag/L2_lossmap/ladder_f/ladder_f_0.35.parquet")
V = ["base", "+dropped", "selection", "geometry", "sel+geo", "sel+geo+cover"]
pw = d.groupby("id")[V].mean(); pw["mode"] = sv["mode"].reindex(pw.index); pw["unf"] = sv.unf.reindex(pw.index); pw["s"] = sv.s.reindex(pw.index)
pw["cell"] = np.where(pw["mode"].isin(["bw", "pal"]), "scan", "rgbx") + "_" + np.where(pw.unf == 1, "unf", "fam")
pw["g_sel"] = pw.selection - pw.base; pw["g_drop"] = pw["+dropped"] - pw.base; pw["g_geo_after"] = pw["sel+geo"] - pw.selection; pw["g_cov"] = pw["sel+geo+cover"] - pw["sel+geo"]
pd.set_option("display.width", 200)
for c in ("scan_unf", "scan_fam", "rgbx_unf"):
    x = pw[pw.cell == c].sort_values("g_sel", ascending=False)
    print(f"\n{c}: n {len(x)} | mean gains (pt): selection {x.g_sel.mean() * 100:.2f}, +dropped {x.g_drop.mean() * 100:.2f}, geometry after selection {x.g_geo_after.mean() * 100:.2f}, coverage {x.g_cov.mean() * 100:.2f}")
    print("  top-5 wells by selection gain:"); print(x[["mode", "s", "base", "g_sel", "g_drop", "g_geo_after", "g_cov"]].head(5).round(3).to_string())
    for k in (1, 2, 3):
        y = x.iloc[k:]
        print(f"  without the top-{k} selection wells: selection {y.g_sel.mean() * 100:.2f}, coverage {y.g_cov.mean() * 100:.2f}, base {y.base.mean():.4f}")
    xc = pw[pw.cell == c].sort_values("g_cov", ascending=False)
    for k in (1, 2):
        y = xc.iloc[k:]
        print(f"  without the top-{k} coverage wells: selection {y.g_sel.mean() * 100:.2f}, coverage {y.g_cov.mean() * 100:.2f}")
ref = pw[pw.cell == "rgbx_fam"]
print(f"\nrgbx_fam reference: selection {ref.g_sel.mean() * 100:.2f}, geometry after selection {ref.g_geo_after.mean() * 100:.2f}, coverage {ref.g_cov.mean() * 100:.2f}, base {ref.base.mean():.4f}")
# median-based view (robust to single wells)
print("median per-well gains by cell (pt): " + pw.groupby("cell")[["g_sel", "g_geo_after", "g_cov"]].median().mul(100).round(2).to_string().replace("\n", " | "))
