import pandas as pd, numpy as np
X = "/workspace/scratch/fx"; t = pd.read_parquet(f"{X}/dupl/pbun_test.parquet"); T = pd.read_parquet(f"{X}/expS_test2.parquet"); v = pd.read_parquet(f"{X}/dupl/pbun_val.parquet"); G = pd.read_parquet(f"{X}/dupl/wells.parquet")
def agg(d, W):
    d = d.copy(); d["sp"] = d.f.map(lambda a: float(np.sum(a))); d["nc"] = d.f.map(len); g = d.groupby("id").agg(nw=("ya", "size"), med=("kb", "median"), mx=("kb", "max"), mn=("kb", "min"), mean=("kb", "mean"), sp=("sp", "mean"), nc=("nc", "median"), kept=("kept", "median"), x=("x", "median")); g["const"] = d.groupby("id").kb.agg(lambda s: (s == s.median()).mean()); g["W"] = W; return g
a = agg(t, T.W); b = agg(v, G.W)
for nm, g in (("test", a), ("held-out", b)):
    for lab, q in (("narrow", g[g.W < 1200]), ("1,700 px family", g[g.W == 1700])):
        z = q[q.mx >= 4]; print(f"{nm} {lab}: {len(q)} wells, with a kept bundle >= 4 somewhere {len(z)} ({100 * len(z) / len(g):.1f} % of all) | median size {z.med.round().value_counts().sort_index().to_dict()} | constant in {z['const'].mean():.2f} of windows")
z = a[(a.W < 1200) & (a.mx >= 4)].sort_values("const"); z["ES"] = T.ES; print(z.round(2).to_string())
