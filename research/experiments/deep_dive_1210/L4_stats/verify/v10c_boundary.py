"""exact best score of the 7 worst b12 wells over all non-label variants (dec/ before 12-10 + best15 + pw/), as in t1d_oracle"""
import glob, os, numpy as np, pandas as pd
D = "/workspace/scratch/dec/"
ids = ["fff8a87b", "fc78d0f2", "fb4c2baf", "f8987ec5", "fee92755", "fab67445", "f2091ad8"]
mx = {i: 0.0 for i in ids}; arg = {}
for f in glob.glob(D + "*.parquet") + glob.glob("/workspace/scratch/diag/L4_stats/pw/*.parquet"):
    t = os.path.basename(f)[:-8]
    if os.path.getmtime(f) >= 1796860800 and "best15" not in t and "/pw/" not in f: continue
    if t.startswith(("or_", "orc2", "orcb_orc", "gtmask", "apply_insample", "trim_", "L")) or "oracle" in t: continue
    s = pd.read_parquet(f)["s"]
    for i in ids:
        if i in s.index and s[i] > mx[i]: mx[i] = float(s[i]); arg[i] = t
for i in ids: print(i, f"{mx[i]:.5f}", arg.get(i))
