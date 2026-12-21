"""VERIFY L2-F9: per-well SD of (sub15 - version) over all realistic per-well files in /dec/ (mean 0.85-0.93), test-weighted;
SE of a 300-well paired difference. All our versions share labels/second-stage recipe, so this is a LOWER bound for another team."""
import glob, os
import numpy as np, pandas as pd
v = pd.read_parquet("/workspace/scratch/diag/L2_lossmap/verify/v1_wells.parquet")
w = v.w / v.w.sum(); s15 = v.s
bad = ("oracle", "insample", "true", "zone", "or_", "orc", "gt", "perfect", "best15", "ideal", "cheat", "lab", "l2v")
rows = []
for f in sorted(glob.glob("/workspace/scratch/dec/*.parquet")):
    nm = os.path.basename(f)[:-8]
    if any(b in nm.lower() for b in bad): continue
    s = pd.read_parquet(f).s
    if len(s) != 415 or s.isna().any(): continue
    s = s.reindex(v.index)
    if not (0.85 <= s.mean() <= 0.93): continue
    d = s15 - s; mu = (w * d).sum(); sd = np.sqrt((w * (d - mu) ** 2).sum()); sdp = d.std()
    rows.append(dict(name=nm, mean=s.mean(), gap_test_pts=mu * 100, sd_test=sd, sd_plain=sdp, corr=np.corrcoef(s15, s)[0, 1]))
r = pd.DataFrame(rows).sort_values("sd_test")
print(len(r), "versions"); print(r.describe().round(4).to_string())
print("largest per-well SD of the difference:"); print(r.tail(8).round(4).to_string(index=False))
print("SE over 300 wells for sd = 0.058 / 0.08 / 0.10 / 0.12: ", [round(x / np.sqrt(300) * 100, 2) for x in (0.058, 0.08, 0.10, 0.12)])
print("plain per-well SD of s: %.4f | test-weighted: %.4f" % (v.s.std(), np.sqrt((w * (v.s - (w * v.s).sum()) ** 2).sum())))
