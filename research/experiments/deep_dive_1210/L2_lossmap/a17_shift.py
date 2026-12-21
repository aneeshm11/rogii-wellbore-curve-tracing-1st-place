"""L2 lens: do TEST wells of a (mode x fam) cell behave like the b12 wells of that cell? Label-free per-well statistics
of submission 15's candidates (shared tables): share of candidates in the uncertain band 0.1 <= f < 0.9, kept candidates
per window, mean f of kept candidates, share of member disagreement (some p >= 0.35, some < 0.35)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L2_lossmap")
from common import *
pd.set_option("display.width", 250)
cols = ["id", "ya", "f", "p0", "p1", "p2", "p3", "p4"]
def stats(path):
    t = pd.read_parquet(path, columns=cols)
    P = t[["p0", "p1", "p2", "p3", "p4"]].fillna(0).values >= 0.35
    t["unc"] = (t.f >= 0.1) & (t.f < 0.9); t["kept"] = t.f >= 0.35; t["dis"] = P.any(1) & ~P.all(1)
    g = t.groupby("id")
    return pd.DataFrame({"unc": g.unc.mean(), "kept_per_win": g.kept.sum() / g.ya.nunique(), "f_kept": g.apply(lambda x: x.f[x.kept].mean()),
                         "dis": g.dis.mean(), "nwin_pred": g.ya.nunique()})
sv = stats("/workspace/scratch/diag/shared/best_val_table.parquet")
st = stats("/workspace/scratch/diag/shared/best_test_table.parquet")
v = pd.read_parquet(f"{OUT}/perwell_b12_full2.parquet"); t = pd.read_parquet(f"{OUT}/test_wells_fam.parquet")
sv = sv.join(v[["mode", "fam_n", "s"]]); st = st.join(t[["mode", "fam_n"]])
for d in (sv, st): d["fam2"] = np.where(d.fam_n < 20, "unfam", "fam")
rows = []
for (mo, f2), x in st.groupby(["mode", "fam2"]):
    y = sv[(sv["mode"] == mo) & (sv.fam2 == f2)]
    r = dict(mode=mo, fam2=f2, n_test=len(x), n_b12=len(y))
    for c in ["unc", "dis", "kept_per_win", "f_kept"]:
        r[c + "_test"] = x[c].median(); r[c + "_b12"] = y[c].median() if len(y) else np.nan
    rows.append(r)
print("medians per cell (label-free statistics of submission 15):"); print(pd.DataFrame(rows).round(4).to_string(index=False))
# how well do these label-free statistics predict the b12 well score? (Spearman)
from scipy.stats import spearmanr
for c in ["unc", "dis", "kept_per_win", "f_kept"]:
    r, p = spearmanr(sv[c], sv.s, nan_policy="omit"); print(f"b12: spearman(s, {c}) = {r:+.3f} (p {p:.1e})")
# predicted test score from a simple model on b12: s ~ unc + dis + mode (OLS), applied to test wells
import numpy.linalg as la
def X_(d):
    return np.column_stack([np.ones(len(d)), d.unc.values, d.dis.values] + [(d["mode"] == m).astype(float).values for m in ["bw", "pal", "rgba"]])
ok = sv[["unc", "dis"]].notna().all(1)
b, *_ = la.lstsq(X_(sv[ok]), sv.s[ok].values, rcond=None)
okt = st[["unc", "dis"]].notna().all(1)
pt = X_(st[okt]) @ b
print(f"label-free predictor (OLS on b12: s ~ unc + dis + mode) applied to the 1,000 test wells: mean predicted s {pt.mean():.4f}"
      f" | same predictor on b12 {(X_(sv[ok]) @ b).mean():.4f} (b12 actual {sv.s.mean():.4f}); unfam test {pt[(st[okt].fam_n < 20).values].mean():.4f} / fam test {pt[(st[okt].fam_n >= 20).values].mean():.4f}")
