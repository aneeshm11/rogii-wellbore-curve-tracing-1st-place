"""Paired per-well analysis of v7_trw_kshot.py (leave-family-out, 1,059 a01r training-well dumps)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/diag/L3_convention")
from lib import data
import l3lib
P = data.TEST_MODE_P
pw = pd.read_parquet("/workspace/scratch/diag/L3_convention/verify/v7_trw_perwell.parquet")
ids = pw.index
w = data.wells_table().set_index("id"); mode = w["mode"].reindex(ids)
fk = l3lib.family_keys(list(ids)); nref = fk.fam0.map(fk.fam0.value_counts()) - 1
small = fk.fam_tr < 20


def rep(a, b, m, lab):
    m = m.reindex(ids).fillna(False).astype(bool)
    d = (pw[b] - pw[a])[m]; md = mode[m]; nm = md.value_counts()
    wt = md.map(lambda x: P[x] / nm[x]).astype(float); wt = wt / wt.sum(); dm = float((wt * d).sum()); se = float(np.sqrt((wt ** 2 * (d - dm) ** 2).sum()))
    print(f"  {b:7s} {lab:26s} n {int(m.sum()):4d} | {pw[a][m].mean():.4f} -> {pw[b][m].mean():.4f} | plain {d.mean() * 100:+.3f} +- {d.std(ddof=1) / np.sqrt(len(d)) * 100:.3f} pt | "
          f"rw {dm * 100:+.3f} +- {se * 100:.3f} | better {int((d > 0.002).sum())} worse {int((d < -0.002).sum())}")


groups = {"all": pd.Series(True, index=ids), "has refs": nref >= 1, "no refs (control)": nref == 0,
          "refs & small fam (<20)": (nref >= 1) & small, "refs & large fam": (nref >= 1) & ~small,
          "refs & bw/pal": (nref >= 1) & mode.isin(["bw", "pal"]), "refs & rgb/rgba": (nref >= 1) & mode.isin(["rgb", "rgba"]),
          "refs>=3 & small fam": (nref >= 3) & small}
for v in [c for c in pw.columns if c != "base"]:
    for g, m in groups.items():
        rep("base", v, m, g)
# share of the perfect-decision gap closed
for v in [c for c in pw.columns if c not in ("base", "orc_all")]:
    for g in ("all", "refs & small fam (<20)", "refs & bw/pal"):
        m = groups[g].reindex(ids).fillna(False).astype(bool)
        gap = (pw.orc_all - pw.base)[m].mean(); got = (pw[v] - pw.base)[m].mean()
        print(f"  gap closed by {v:5s} in {g:24s}: {got * 100:+.3f} of {gap * 100:+.3f} pt = {got / gap * 100:+.1f} %")
