"""L2 lens, item 3: test-weighted budget. Count TEST wells per (mode x familiarity bin), reweight b12 per-well scores of
submission 15 to that composition, predict the test score, locate the test loss, bootstrap the uncertainty."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L2_lossmap")
from common import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
v = pd.read_parquet(f"{OUT}/perwell_b12.parquet"); _, t, _ = tables()
v["fam"] = fam_bin(v.fam_n); t["fam"] = fam_bin(t.fam_n)
modes = ["bw", "gray", "pal", "rgb", "rgba"]

ct = t.groupby(["mode", "fam"], observed=False).size().rename("test")
cv = v.groupby(["mode", "fam"], observed=False).size().rename("b12")
cell = pd.concat([ct, cv], axis=1).fillna(0).astype(int)
cell["test_share"] = cell.test / cell.test.sum()
cell["b12_share"] = cell.b12 / cell.b12.sum()
mv = v.groupby(["mode", "fam"], observed=False).s.mean()
cell["b12_mean_s"] = mv
print("== composition: TEST vs b12 per (mode x familiarity) ==")
print(cell.round(4).to_string())
print("\nfamiliarity share  test:", (t.groupby("fam", observed=False).size() / len(t)).round(3).to_dict(),
      "| b12:", (v.groupby("fam", observed=False).size() / len(v)).round(3).to_dict())
print("unfamiliar (<20) share: test %.3f | b12 %.3f" % ((t.fam_n < 20).mean(), (v.fam_n < 20).mean()))
print("\nTEST mode x fam crosstab (counts):"); print(pd.crosstab(t["mode"], t.fam).to_string())
print("\nb12 mode x fam crosstab (counts):"); print(pd.crosstab(v["mode"], v.fam).to_string())


def cell_means(vv, fam_col, fallback="mode"):
    """Per (mode, fam) mean of b12; empty cells -> pooled neighbour (same mode, merge adjacent fam bins), then same fam bin
    across modes."""
    m = vv.groupby(["mode", fam_col], observed=False).s.agg(["mean", "size"])
    return m


def predict(vv, tt, fam_col, labs, min_n=1, rng=None):
    """Test-composition estimate: sum_cell test_share * mean_b12(cell). Cells with < min_n b12 wells borrow, in order:
    the same mode with fam bins merged to <20 / >=20, then the mode mean. gray (no b12 well) uses the overall fam-bin mean."""
    if rng is not None:                      # stratified bootstrap within mode x fam
        vv = vv.groupby(["mode", fam_col], observed=True, group_keys=False).apply(lambda g: g.sample(len(g), replace=True, random_state=rng.integers(1 << 31)))
    est = 0.0; rows = []
    unf = lambda f: f in ("0", "1-4", "5-19")
    for (mo, fb), n_te in tt.groupby(["mode", fam_col], observed=True).size().items():
        g = vv[(vv["mode"] == mo) & (vv[fam_col] == fb)]
        src = "cell"
        if len(g) < min_n:
            g = vv[(vv["mode"] == mo) & (vv[fam_col].map(unf) == unf(fb))]; src = "mode+fam2"
        if len(g) < min_n:
            g = vv[vv["mode"] == mo]; src = "mode"
        if len(g) == 0:
            g = vv[vv[fam_col] == fb]; src = "fam(all modes)"
        mu = g.s.mean(); est += n_te / len(tt) * mu
        rows.append(dict(mode=mo, fam=fb, test=n_te, n_b12_used=len(g), src=src, mean_s=mu))
    return est, pd.DataFrame(rows)


est, rows = predict(v, t, "fam", FAM_LAB, min_n=1)
rows["test_loss_pts"] = rows.test / len(t) * (1 - rows.mean_s) * 100
rows["share_of_test_loss"] = rows.test_loss_pts / rows.test_loss_pts.sum()
print("\n== test-weighted budget: mode x fam (5 bins), min 1 b12 well per cell ==")
print(rows.round(4).to_string())
print(f"predicted test score (mode x fam5, min_n 1): {est:.4f}  | sum of loss pts {rows.test_loss_pts.sum():.3f}")
for mn in (3, 5, 10):
    e, r = predict(v, t, "fam", FAM_LAB, min_n=mn)
    print(f"predicted test score (mode x fam5, min_n {mn}): {e:.4f}  | cells borrowing: {int((r.src != 'cell').sum())}")
# 2-bin familiarity
v["fam2"] = np.where(v.fam_n < 20, "<20", ">=20"); t["fam2"] = np.where(t.fam_n < 20, "<20", ">=20")
e2, r2 = predict(v, t, "fam2", ["<20", ">=20"], min_n=1)
r2["test_loss_pts"] = r2.test / len(t) * (1 - r2.mean_s) * 100
print("\n== mode x fam2 (<20 / >=20) =="); print(r2.round(4).to_string()); print(f"predicted test score (mode x fam2): {e2:.4f}")
# familiarity only
ef = sum((t.fam == b).mean() * v[v.fam == b].s.mean() for b in FAM_LAB)
print(f"familiarity-only reweighting (5 bins): {ef:.4f} | mode-only: {reweight_mode(v.s, v['mode']):.4f} | plain b12: {v.s.mean():.4f}")

# bootstrap (stratified within cells, 1000 reps) for the main estimators
rng = np.random.default_rng(0)
B = 400
bs5 = []; bs2 = []; bsm = []
for b in range(B):
    vb = v.groupby(["mode", "fam"], observed=True, group_keys=False).apply(lambda g: g.sample(len(g), replace=True, random_state=rng.integers(1 << 31)))
    bs5.append(predict(vb, t, "fam", FAM_LAB, min_n=1)[0])
    vb["fam2"] = np.where(vb.fam_n < 20, "<20", ">=20")
    bs2.append(predict(vb, t, "fam2", ["<20", ">=20"], min_n=1)[0])
    bsm.append(reweight_mode(vb.s, vb["mode"]))
for nm, a in (("mode x fam5", bs5), ("mode x fam2", bs2), ("mode only", bsm)):
    a = np.asarray(a); print(f"bootstrap {nm}: mean {a.mean():.4f} sd {a.std():.4f} 90% [{np.quantile(a, .05):.4f}, {np.quantile(a, .95):.4f}]")
rows.to_parquet(f"{OUT}/test_cells_fam5.parquet")
t.to_parquet(f"{OUT}/test_wells_fam.parquet")
