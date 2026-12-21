"""VERIFY L2-F4 label-free predictor: decompose its test prediction into the mode term and the (unc, dis) term; check whether
the test-side (unc, dis) distribution is comparable (test wells are pseudo-labelled training data of the first stage)."""
import sys
import numpy as np, pandas as pd, numpy.linalg as la
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
cols = ["id", "ya", "f", "p0", "p1", "p2", "p3", "p4"]
def stats(path):
    t = pd.read_parquet(path, columns=cols)
    P = t[["p0", "p1", "p2", "p3", "p4"]].fillna(0).values >= 0.35
    t["unc"] = (t.f >= 0.1) & (t.f < 0.9); t["dis"] = P.any(1) & ~P.all(1)
    g = t.groupby("id"); return pd.DataFrame({"unc": g.unc.mean(), "dis": g.dis.mean()})
sv = stats("/workspace/scratch/diag/shared/best_val_table.parquet"); st = stats("/workspace/scratch/diag/shared/best_test_table.parquet")
v = pd.read_parquet("/workspace/scratch/diag/L2_lossmap/verify/v1_wells.parquet"); sv = sv.join(v[["mode", "s"]])
tt = data.test_table().set_index("id"); st = st.join(tt[["mode"]])
def X_(d, feats):
    return np.column_stack([np.ones(len(d))] + [d[f].values for f in feats] + [(d["mode"] == m).astype(float).values for m in ["bw", "pal", "rgba"]])
for feats in ([], ["unc"], ["dis"], ["unc", "dis"]):
    b, *_ = la.lstsq(X_(sv, feats), sv.s.values, rcond=None)
    pt = X_(st, feats) @ b; pv = X_(sv, feats) @ b
    r2 = 1 - ((sv.s - pv) ** 2).sum() / ((sv.s - sv.s.mean()) ** 2).sum()
    print(f"features mode + {feats}: test mean prediction {pt.mean():.4f} | b12 in-sample R2 {r2:.3f} | coef {np.round(b[1:1 + len(feats)], 3).tolist()}")
print("\nmean unc / dis: b12 %.4f / %.4f | test %.4f / %.4f" % (sv.unc.mean(), sv.dis.mean(), st.unc.mean(), st.dis.mean()))
