"""Matching-free test of a family convention: per well, the number and share of its substantial chains (>= 3 labelled
windows) that are annotated; how much of the variance between wells is explained by the family (W x mode, and W x
mode x TIFF fingerprint)? Intraclass correlation ICC(1) over families with >= 3 wells. If annotators of a family traced
a fixed set of curve types, the count of annotated curves would be nearly constant inside the family."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L3_convention")
import l3lib
t = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet")
c = l3lib.chain_table(t, score_cols=["f"])
fk = l3lib.family_keys(c.id.unique())
s = c[c.nl >= 3]
w = s.groupby("id").agg(n_sub=("y", "size"), n_ann=("y", "sum"), share=("y", "mean"), n_kept=("f_dl", lambda x: float((x >= 0.5).sum())))
w["fam0"] = fk.fam0.reindex(w.index); w["fam1"] = fk.fam1.reindex(w.index); w["fam_tr"] = fk.fam_tr.reindex(w.index)
w["err"] = (w.n_kept - w.n_ann)          # model's surplus of kept substantial chains
def icc(df, g, col):
    d = df.groupby(g).filter(lambda x: len(x) >= 3)
    k = d.groupby(g)[col]; n_i = k.size(); N = len(d); a = len(n_i)
    msb = (n_i * (k.mean() - d[col].mean()) ** 2).sum() / (a - 1); msw = ((d[col] - k.transform("mean")) ** 2).sum() / (N - a)
    n0 = (N - (n_i ** 2).sum() / N) / (a - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw), a, N
for col in ("n_ann", "share", "n_sub", "err"):
    for g in ("fam0", "fam1"):
        r, a, N = icc(w, g, col)
        print(f"ICC({col:6s} | {g}) = {r:+.3f}  ({a} families, {N} wells)")
# within-family spread of the annotated count in the larger families
d = w.groupby("fam0").filter(lambda x: len(x) >= 8)
print(d.groupby("fam0").agg(wells=("n_ann", "size"), ann_mean=("n_ann", "mean"), ann_sd=("n_ann", "std"), sub_mean=("n_sub", "mean"), share_mean=("share", "mean"), share_sd=("share", "std")).round(2).to_string())
