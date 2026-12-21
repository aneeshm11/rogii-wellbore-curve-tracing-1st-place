"""VERIFY L2-F2 nuance: how many unanimous errors are 'unanimous' only because members never proposed the candidate (ens_n < 5,
absent member = score 0 = dropped)? Uses the official-path per-well results of v2 for the overall shares; here counts + approx impact."""
import numpy as np, pandas as pd
t = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "ya", "k", "f", "p0", "p1", "p2", "p3", "p4", "counted", "paired", "ens_n"])
t = t[t.counted.astype(bool) & t.paired.notna()].copy()
win = pd.read_parquet("/workspace/scratch/diag/L2_lossmap/win_f.parquet", columns=["id", "ya", "nwin", "den"])
w = pd.read_parquet("/workspace/scratch/diag/L2_lossmap/verify/v1_wells.parquet").w
t = t.merge(win, on=["id", "ya"], how="left"); t["imp"] = np.where(t.den > 0, 0.5 / t.den, 0) * t.id.map(w) / t.nwin * 100
y = t.paired.values == 1; kept = t.f.values >= 0.35; P = t[["p0", "p1", "p2", "p3", "p4"]].values >= 0.35
nr = np.where(y[:, None], P, ~P).sum(1); err = kept != y; un = err & (nr == 0)
t["etype"] = np.where(kept, "FP kept", "FN dropped"); t["ens5"] = np.where(t.ens_n == 5, "all 5 proposed", "<5 proposed")
x = t[un]
print("unanimous errors by type x proposal coverage (count, approx test pts, share of unanimous impact):")
o = x.groupby(["etype", "ens5"]).imp.agg(["size", "sum"]); o["share"] = o["sum"] / o["sum"].sum(); print(o.round(3).to_string())
print("\nNON-unanimous errors (some member right) by type x proposal coverage:")
x = t[err & (nr > 0)]
o = x.groupby(["etype", "ens5"]).imp.agg(["size", "sum"]); o["share"] = o["sum"] / o["sum"].sum(); print(o.round(3).to_string())
# FN where a proposing member kept it (p >= 0.35) but fusion dropped: dilution by absent members?
fn = t[err & ~kept & (nr > 0)]
print("FN fixable: max member p quantiles", np.round(np.quantile(fn[["p0", "p1", "p2", "p3", "p4"]].max(1), [.1, .25, .5, .75, .9]), 3).tolist(),
      "| mean n members proposing", round(float(fn.ens_n.mean()), 2))
