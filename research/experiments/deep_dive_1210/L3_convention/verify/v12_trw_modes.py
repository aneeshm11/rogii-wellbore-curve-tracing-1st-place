"""Small-family group of v7 by mode, 95 % upper bounds per well, and the 1700_rgb (kx_n extrapolation) split."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/diag/L3_convention")
import l3lib
from lib import data
pw = pd.read_parquet("/workspace/scratch/diag/L3_convention/verify/v7_trw_perwell.parquet"); ids = pw.index
fk = l3lib.family_keys(list(ids)); nref = fk.fam0.map(fk.fam0.value_counts()) - 1; small = fk.fam_tr < 20
mode = data.wells_table().set_index("id")["mode"].reindex(ids)
g = (nref >= 1) & small
print("small-family wells with refs by mode:", mode[g].value_counts().to_dict(), "| families", fk.fam0[g].nunique())
for m in ["bw", "pal", "rgb", "rgba", "gray"]:
    mm = g & (mode == m)
    if mm.sum():
        print(m, int(mm.sum()), " ".join(f"{v} {((pw[v] - pw.base) * 100)[mm].mean():+.3f} +- {((pw[v] - pw.base) * 100)[mm].std() / np.sqrt(mm.sum()):.3f}" for v in ["Lall", "L3", "Pall"]))
for v in ["Lall", "L3", "Pall"]:
    dd = ((pw[v] - pw.base) * 100)[g]
    print(f"{v} small-fam mean {dd.mean():+.3f}, 95% upper {dd.mean() + 1.96 * dd.std() / np.sqrt(len(dd)):+.3f} pt per well")
d = (pw.Lall - pw.base) * 100; f17 = fk.fam0 == "1700_rgb"; ol = (nref >= 1) & ~small & ~f17
print(f"Lall: 1700_rgb wells {int(f17.sum())} {d[f17].mean():+.3f} +- {d[f17].std() / np.sqrt(f17.sum()):.3f} | other large families {int(ol.sum())} {d[ol].mean():+.3f} +- {d[ol].std() / np.sqrt(ol.sum()):.3f}")
