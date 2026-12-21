"""L2 lens: resolution-tagged TIFFs as a further test-composition axis (beyond mode x familiarity)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L2_lossmap")
from common import *
pd.set_option("display.width", 250)
g = pd.read_parquet("/workspace/scratch/tiff/tags.parquet").set_index("id")
v = pd.read_parquet(f"{OUT}/perwell_b12_full2.parquet"); t = pd.read_parquet(f"{OUT}/test_wells_fam.parquet")
v["tag"] = g.has_res.reindex(v.index).fillna(-1).astype(int); t["tag"] = g.has_res.reindex(t.index).fillna(-1).astype(int)
print("tag share: b12 %.3f | test %.3f" % ((v.tag == 1).mean(), (t.tag == 1).mean()))
v["fam2"] = np.where(v.fam_n < 20, "unfam", "fam"); t["fam2"] = np.where(t.fam_n < 20, "unfam", "fam")
print("\nb12: mean s by mode x fam2 x tag (n)"); print(v.groupby(["mode", "fam2", "tag"]).s.agg(["size", "mean"]).round(3).unstack("tag").to_string())
print("\ntest counts by mode x fam2 x tag"); print(t.groupby(["mode", "fam2", "tag"]).size().unstack("tag").fillna(0).astype(int).to_string())
# within-cell tag effect (pooled, paired by cell): OLS s ~ cell dummies + tag
import numpy.linalg as la
d = v.copy(); cells = pd.get_dummies(d["mode"] + "_" + d.fam2, drop_first=False).astype(float)
X = np.column_stack([cells.values, (d.tag == 1).astype(float).values])
b, *_ = la.lstsq(X, d.s.values, rcond=None); res = d.s.values - X @ b; s2 = res @ res / (len(d) - X.shape[1]); se = np.sqrt(np.diag(s2 * la.pinv(X.T @ X)))
print(f"\nwithin (mode x fam2) cell, tagged - untagged: {b[-1]:+.4f} +- {se[-1]:.4f} (all wells)")
d2 = d[d.s > 0]; cells2 = pd.get_dummies(d2["mode"] + "_" + d2.fam2).astype(float); X2 = np.column_stack([cells2.values, (d2.tag == 1).astype(float).values])
b2, *_ = la.lstsq(X2, d2.s.values, rcond=None); r2 = d2.s.values - X2 @ b2; s22 = r2 @ r2 / (len(d2) - X2.shape[1]); se2 = np.sqrt(np.diag(s22 * la.pinv(X2.T @ X2)))
print(f"within cell, tagged - untagged, zero wells excluded: {b2[-1]:+.4f} +- {se2[-1]:.4f}")
# implied extra shift: test cell tag share - b12 cell tag share, times the within-cell tag effect
sh = []
for (mo, f2), x in t.groupby(["mode", "fam2"]):
    vb = v[(v["mode"] == mo) & (v.fam2 == f2)]
    sh.append(dict(mode=mo, fam2=f2, test=len(x), tag_test=(x.tag == 1).mean(), tag_b12=(vb.tag == 1).mean() if len(vb) else np.nan, n_b12=len(vb)))
sh = pd.DataFrame(sh); print(sh.round(3).to_string())
shift = (sh.test / sh.test.sum() * (sh.tag_test - sh.tag_b12.fillna(sh.tag_test))).sum() * b[-1] * 100
print(f"implied additional test shift from tag composition (within-cell effect x share difference): {shift:+.3f} pts")
