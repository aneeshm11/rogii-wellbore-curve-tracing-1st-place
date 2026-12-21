"""12-19: gated single-copy table: a candidate stays kept (f >= tau) only if the original two-copy first stage is confident about
the same curve (gate g >= gmin, from gate.py); a window left without a kept candidate keeps its candidate with the largest g
(lifted to tau + 0.01).   gate_table.py <fused table> <gate parquet> <out parquet> [gmin=0.5] [tau=0.35]"""
import sys, numpy as np, pandas as pd
src, gate, out = sys.argv[1:4]; gmin = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5; tau = float(sys.argv[5]) if len(sys.argv) > 5 else 0.35
t = pd.read_parquet(src); g = pd.read_parquet(gate)[["id", "ya", "k", "g"]]
t = t.merge(g, on=["id", "ya", "k"], how="left"); t["g"] = t.g.fillna(0.0)
f0 = t.f.values.copy(); f = f0.copy(); f[(f0 >= tau) & (t.g.values < gmin)] = 0.0; t["f"] = f; n_fill = 0
for (wid, ya), idx in t.groupby(["id", "ya"]).groups.items():
    idx = np.asarray(idx)
    if (t.f.values[idx] >= tau).any() or not (f0[idx] >= 0.05).any():
        continue
    j = idx[np.lexsort((f0[idx], t.g.values[idx]))[-1]]
    t.loc[j, "f"] = tau + 0.01; n_fill += 1
rep = t.assign(k0=f0 >= tau, k1=t.f >= tau).groupby("id").agg(windows=("ya", "nunique"), kept_before=("k0", "sum"), kept_after=("k1", "sum"))
print(rep.to_string()); print("windows filled by the largest gate:", n_fill)
t.drop(columns=["g"]).to_parquet(out)
