"""L8: second-stage calibration on b12 by group (scanned / rgb-rgba x familiar / unfamiliar): share of counted candidates
that pair, per fused-score bin; kept precision vs mean score; dropped candidates that were annotated. Light job."""
import numpy as np, pandas as pd
pd.set_option("display.width", 220)
S = "/workspace/scratch/diag/shared"; OUT = "/workspace/scratch/diag/L8_testside"
v = pd.read_parquet(f"{S}/best_val_table.parquet", columns=["id", "f", "paired", "counted", "bestF", "mode_id"])
sv = pd.read_parquet(f"{OUT}/wellstats_val.parquet")
v = v[v.counted & v.paired.notna()].copy()
v["unf"] = v.id.map(sv.unf); v["scan"] = v.mode_id.isin([2, 3])
v["grp"] = np.where(v.scan, "scan", "rgb/a") + np.where(v.unf == 1, "_unf", "_fam")
v["fb"] = pd.cut(v.f, [0, 0.2, 0.35, 0.5, 0.8, 0.95, 0.99, 1.0], include_lowest=True)
g = v.groupby(["fb", "grp"], observed=True).agg(n=("paired", "size"), paired=("paired", "mean"), f=("f", "mean")).unstack("grp")
print("b12 counted candidates: share paired (= right to keep) by fused-score bin and group:"); print(g.round(3).to_string())
k = v[v.f >= 0.35]
r = k.groupby("grp").agg(n_kept=("paired", "size"), mean_f=("f", "mean"), paired=("paired", "mean"), pairF=("bestF", lambda x: x[k.loc[x.index, 'paired'] == 1].mean()))
r["overconf"] = r.mean_f - r.paired
d = v[v.f < 0.35]; r["dropped_paired"] = d.groupby("grp").paired.mean(); r["n_dropped"] = d.groupby("grp").size()
print("\nkept candidates: mean fused score vs share right (over-confidence), pair F; dropped: share that was annotated:"); print(r.round(3).to_string())
