"""Verify the calibration statements in L7-F4: per-stratum mean f vs paired rate on counted labelled b12 rows; reliability
at both extremes; expected vs realised wrong decisions; uncertain-band shares b12 vs test."""
import numpy as np, pandas as pd
V = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "f", "counted", "paired"])
T = pd.read_parquet("/workspace/scratch/diag/shared/best_test_table.parquet", columns=["id", "f_raw"]).rename(columns={"f_raw": "f"})
tags = pd.read_parquet("/workspace/scratch/tiff/tags.parquet"); tags["id"] = tags.id.astype(str)
man = pd.read_csv("/workspace/rogii/data/train_manifest.csv", dtype={"id": str}); part = dict(zip(man.id, man.part))
tags["part"] = tags.id.map(part).fillna("test"); tags["m"] = tags["mode"].map({"RGB": "rgb", "RGBA": "rgba", "1": "bw", "L": "gray", "P": "pal"})
cnt = tags[tags.part.isin([f"b{i:02d}" for i in range(1, 12)])].groupby(["W", "m"]).size(); info = tags.set_index("id")
for D in (V, T):
    D["id"] = D.id.astype(str); D["m"] = D.id.map(info.m); D["fam"] = np.where(D.id.map(lambda i: cnt.get((info.at[i, "W"], info.at[i, "m"]), 0)) >= 20, "fam", "unf")
L = V[(V.counted == 1) & V.paired.notna()].copy()
g = L.groupby(["m", "fam"]).agg(n=("f", "size"), wells=("id", "nunique"), mean_f=("f", "mean"), paired=("paired", "mean")); g["gap_pt"] = (g.mean_f - g.paired) * 100
print("per stratum, counted labelled rows:"); print(g.round(3).to_string())
L["b"] = pd.cut(L.f, [0, .05, .35, .95, 1.01], right=False)
r = L.groupby("b", observed=True).agg(n=("f", "size"), f=("f", "mean"), paired=("paired", "mean"))
r["exp_err"] = np.where(r.index.map(lambda b: b.left) < .35, r.f, 1 - r.f) * r.n; r["real_err"] = np.where(r.index.map(lambda b: b.left) < .35, r.paired, 1 - r.paired) * r.n
print("\nreliability at the extremes:"); print(r.round(3).to_string())
print("expected wrong decisions %.0f vs realised %.0f (ratio %.2f)" % (r.exp_err.sum(), r.real_err.sum(), r.real_err.sum() / r.exp_err.sum()))
print("\nuncertain band (0.2 <= f < 0.6) share, all rows, b12 vs test:")
for (m, fa), gv in V.groupby(["m", "fam"]):
    gt = T[(T.m == m) & (T.fam == fa)]
    if len(gt) < 50: continue
    print(f"  {m:5s} {fa}: b12 {((gv.f >= .2) & (gv.f < .6)).mean():.3f} ({gv.id.nunique()} wells) | test {((gt.f >= .2) & (gt.f < .6)).mean():.3f} ({gt.id.nunique()} wells)")
