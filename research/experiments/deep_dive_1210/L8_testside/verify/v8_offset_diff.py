"""VERIFY the q4 reading 'the positive offset grew from d10 (+0.14..+0.28) to the fusion (+0.31..+0.45): the fusion gained
more on the public 300 than b12 predicts' (light).  Noise of the DIFFERENCE of the two offsets = paired b12 bootstrap of
the cell-reweighted difference (fusion - d10) + public-subset noise of the per-well difference."""
import numpy as np, pandas as pd
A = "/workspace/scratch/diag/L8_testside"; D = "/workspace/scratch/dec"
sv = pd.read_parquet(f"{A}/wellstats_val.parquet"); st = pd.read_parquet(f"{A}/wellstats_test.parquet")
a = pd.read_parquet(f"{D}/best15_f_0.35.parquet").s.reindex(sv.index); b = pd.read_parquet(f"{D}/ctrl_s13s_d10_s0_0.35.parquet").s.reindex(sv.index)
dd = (a - b).values
cv = (sv["mode"].replace({"gray": "bw"}) + "_" + np.where(sv.fam < 20, "unf", "fam")).values
ct = (st["mode"].replace({"gray": "bw"}) + "_" + np.where(st.fam < 20, "unf", "fam"))
nt = ct.value_counts()
def est(x, c):
    g = pd.Series(x).groupby(c).mean(); return sum(nt[k] * g[k] for k in nt.index) / nt.sum()
e = est(dd, cv); rng = np.random.default_rng(0); bs = []
idx = {k: np.flatnonzero(cv == k) for k in np.unique(cv)}
for r in range(4000):
    ix = np.concatenate([rng.choice(v, len(v)) for v in idx.values()]); bs.append(est(dd[ix], cv[ix]))
se_b12 = np.std(bs); se_pub = np.std(dd) * np.sqrt(1 / 300 - 1 / 1000); tot = np.sqrt(se_b12 ** 2 + se_pub ** 2)
obs = (0.9070 - 0.9017) - e
print(f"cell-reweighted b12 difference fusion - d10 {e * 100:+.3f} pt (paired bootstrap SE {se_b12 * 100:.3f}); board difference {(0.9070 - 0.9017) * 100:+.3f} pt; "
      f"public-subset SD of the difference {se_pub * 100:.3f} pt | excess of the board over b12 {obs * 100:+.3f} pt = {obs / tot:.2f} SD")
