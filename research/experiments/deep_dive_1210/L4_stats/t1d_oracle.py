"""L4: are the catastrophic wells catastrophic for EVERY pipeline we have? Per-well oracle choice among all distinct
pipelines in dec/ + pw/ (official per-well scores on b12) versus submission 15."""
import glob, os
import numpy as np, pandas as pd
from common import *
b15 = load("best15_f_0.35")
oracle_like = ("or_", "orc2", "orcb_orc", "gtmask", "apply_insample", "trim_", "L")   # label-using variants; other lenses' files
tags = [os.path.basename(f)[:-8] for f in glob.glob(D + "*.parquet") if os.path.getmtime(f) < 1796860800]   # files before 12-10 (pre-audit)
tags = [t for t in tags if not t.startswith(oracle_like) and "oracle" not in t]
V = pd.DataFrame({t: load(t) for t in tags + ["best15_f_0.35"]})
for f in glob.glob("/workspace/scratch/diag/L4_stats/pw/*.parquet"):
    V["pw_" + os.path.basename(f)[:-8]] = pd.read_parquet(f).s.reindex(IDS)
w = weights(by="mode")
best = V.max(1)
print(f"{V.shape[1]} non-oracle pipelines/variants; sub15 rew {100*rw(b15):.2f} | per-well max over all {100*(w*best.values).sum():.2f} "
      f"(+{100*(w*(best-b15).values).sum():.2f} pt) | per-well max over singles only:", end=" ")
singles = [c for c in V.columns if c.startswith("single_")] + ["orcb_s2_0.35", "s2_0.35", "best15_f_0.35"]
bs = V[singles].max(1); print(f"+{100*(w*(bs-b15).values).sum():.2f} pt")
o = np.argsort(b15.values)[:12]
print("\nworst 12 b12 wells of sub15: score | best score of any pipeline | mode | familiarity")
for i in o:
    wid = IDS[i]
    print(f"  {wid}: {b15.iloc[i]:.3f} | {best.iloc[i]:.3f} ({V.iloc[i].idxmax()[:28]}) | {B12.loc[wid,'mode']} | fam {B12.loc[wid,'fam']}")
loss15 = ((1 - b15.values) * w).sum(); lossbest = ((1 - best.values) * w).sum()
print(f"\nreweighted loss: sub15 {100*loss15:.2f} pt; per-well best of all {100*lossbest:.2f} pt -> selection among existing pipelines recovers {100*(loss15-lossbest)/loss15/100:.1%} of it")
