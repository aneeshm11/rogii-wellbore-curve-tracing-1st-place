"""VERIFY L3-F2: ICC(1) of per-well annotated counts / shares within W x mode families, own implementation
(one-way random-effects ANOVA, unbalanced n0), plus a bootstrap CI over families."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L3_convention")
import l3lib
t = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet")
c = l3lib.chain_table(t, score_cols=["f"])
fk = l3lib.family_keys(c.id.unique())
s = c[c.nl >= 3]
w = s.groupby("id").agg(n_ann=("y", "sum"), share=("y", "mean"), n_sub=("y", "size"), n_kept=("f_dl", lambda x: float((x >= 0.5).sum())))
w["err"] = w.n_kept - w.n_ann; w["fam0"] = fk.fam0.reindex(w.index)
d = w.groupby("fam0").filter(lambda x: len(x) >= 3)
def icc1(df, col):
    g = df.groupby("fam0")[col]; k = g.size().values; a = len(k); N = k.sum(); gm = df[col].mean()
    ssb = (k * (g.mean().values - gm) ** 2).sum(); ssw = ((df[col] - g.transform("mean")) ** 2).sum()
    msb = ssb / (a - 1); msw = ssw / (N - a); n0 = (N - (k ** 2).sum() / N) / (a - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw)
rng = np.random.default_rng(0); fams = d.fam0.unique()
for col in ("n_ann", "share", "n_sub", "err"):
    v = icc1(d, col); bs = []
    for _ in range(500):
        pick = rng.choice(fams, len(fams), replace=True)
        dd = pd.concat([d[d.fam0 == f].assign(fam0=f"{f}#{i}") for i, f in enumerate(pick)])
        bs.append(icc1(dd, col))
    print(f"ICC1({col:6s}) = {v:+.3f}  [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] ({d.fam0.nunique()} families, {len(d)} wells)")
# without the dominant family 1700_rgb
d2 = d[d.fam0 != "1700_rgb"]
print("without 1700_rgb: " + " ".join(f"{col} {icc1(d2, col):+.3f}" for col in ("n_ann", "share", "err")) + f" ({d2.fam0.nunique()} families, {len(d2)} wells)")
