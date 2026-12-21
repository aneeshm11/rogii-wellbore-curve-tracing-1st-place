"""Paired per-well differences of the k-shot variants against s2, split by: well has >= 1 other b12 well of its
family (features exist) / not (features NaN: refit noise only); unfamiliar (< 20 training wells of W x mode)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/diag/L3_convention")
from lib import data
import l3lib
D = "/workspace/scratch/dec/"
tag, base, vs = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
a = pd.read_parquet(D + f"L3_{tag}_{base}_0.35.parquet").s
fk = l3lib.family_keys(list(a.index)); nfam = fk.fam0.map(fk.fam0.value_counts()) - 1
mode = data.wells_table().set_index("id")["mode"].reindex(a.index); P = data.TEST_MODE_P
groups = {"has family refs": nfam >= 1, "no family refs (noise ctrl)": nfam == 0, "refs & unfamiliar": (nfam >= 1) & (fk.fam_tr < 20),
          "refs & familiar": (nfam >= 1) & (fk.fam_tr >= 20), "refs & bw/pal": (nfam >= 1) & mode.isin(["bw", "pal"])}
for v in vs:
    b = pd.read_parquet(D + f"L3_{tag}_{v}_0.35.parquet").s.reindex(a.index); d = (b - a) * 100
    out = []
    for g, m in groups.items():
        m = m.reindex(a.index).fillna(False).astype(bool)
        dd = d[m]
        out.append(f"{g}: n {int(m.sum())} {dd.mean():+.3f} +- {dd.std() / np.sqrt(max(1, len(dd))):.3f}")
    # contribution to the total of each group (plain)
    print(f"{v:10s} | " + " | ".join(out))
