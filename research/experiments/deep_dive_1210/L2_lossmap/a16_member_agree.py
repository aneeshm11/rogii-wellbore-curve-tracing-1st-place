"""L2 lens: are the fused pipeline's keep/drop errors shared by all five members (redundant ensemble) or split?
Counted, labelled candidates of the shared table; member scores p0..p4 (d10 hybrid, d11, d12, g31, e22); fused f.
Impact of one error ~ 0.5 / den of its window, TEST (mode x fam) weighted (approximation, see a11)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L2_lossmap")
from common import *
pd.set_option("display.width", 250)
t = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "ya", "k", "f", "p0", "p1", "p2", "p3", "p4", "counted", "paired", "ens_n"])
v = pd.read_parquet(f"{OUT}/perwell_b12_full2.parquet")
win = pd.read_parquet(f"{OUT}/win_f_annot.parquet")[["id", "ya", "nwin", "den"]]
t = t[t.counted & t.paired.notna()].merge(win, on=["id", "ya"], how="left").merge(v[["w_test"]], left_on="id", right_index=True)
t["imp"] = np.where(t.den > 0, 0.5 / t.den, 0) * t.w_test / t.nwin * 100
P = t[["p0", "p1", "p2", "p3", "p4"]].values
y = t.paired.values == 1
kept_m = P >= 0.35
right_m = np.where(y[:, None], kept_m, ~kept_m)
t["n_right"] = right_m.sum(1)
t["kept"] = t.f >= 0.35; t["err"] = t.kept != y
print(f"counted labelled candidates {len(t)}; fused errors {int(t.err.sum())} (approx test pts {t.imp[t.err].sum():.3f})")
o = t[t.err].groupby("n_right").imp.agg(["size", "sum"]); o["share"] = o["sum"] / o["sum"].sum()
print("fused errors by number of members (of 5) that decided right:"); print(o.round(3).to_string())
# distance of the fused score from the threshold for errors
e = t[t.err]
print("fused score of the errors: FP (kept, unannotated) quantiles", e[e.kept].f.quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
print("                           FN (dropped, annotated) quantiles", e[~e.kept].f.quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
conf = (e.kept & (e.f >= 0.8)) | (~e.kept & (e.f <= 0.1))
print(f"confident errors (FP with f >= 0.8 or FN with f <= 0.1): {conf.mean():.1%} of errors, {e.imp[conf].sum() / e.imp.sum():.1%} of their test impact")
# members' own error impact (each member alone at 0.35, same candidates)
for j in range(5):
    ej = kept_m[:, j] != y
    print(f"  member p{j}: errors {int(ej.sum())}, approx test pts {t.imp[ej].sum():.3f}")
print(f"  fused f: errors {int(t.err.sum())}, approx test pts {t.imp[t.err].sum():.3f} | majority vote: {t.imp[(kept_m.sum(1) >= 3) != y].sum():.3f}"
      f" | oracle 'any member right' would leave {t.imp[t.err & (t.n_right == 0)].sum():.3f}")
# candidates with no member score (cluster missing in some members)
print("ens_n distribution among errors:", e.ens_n.value_counts().sort_index().to_dict() if "ens_n" in e else "n/a")

# ---- where are the unanimous confident errors? ----
tb = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "ya", "k", "ch"])
t = t.merge(tb, on=["id", "ya", "k"], how="left")
ch = t.groupby(["id", "ch"]).paired.agg(["size", "sum"])
ch["cls"] = np.where(ch["sum"] == 0, "never annotated", np.where(ch["sum"] == ch["size"], "always annotated", "mixed"))
t = t.merge(ch[["cls"]], left_on=["id", "ch"], right_index=True, how="left")
t = t.merge(v[["mode", "fam_n"]], left_on="id", right_index=True)
t["fam2"] = np.where(t.fam_n < 20, "unfam", "fam")
t["etype"] = np.where(~t.err, "ok", np.where(t.kept, "FP", "FN"))
t["uc"] = t.err & (t.n_right == 0) & (((t.kept) & (t.f >= 0.8)) | ((~t.kept) & (t.f <= 0.1)))
print(f"\nunanimous AND confident errors: {int(t.uc.sum())} candidates, approx test pts {t.imp[t.uc].sum():.3f} ({t.imp[t.uc].sum() / t.imp[t.err].sum():.1%} of the error impact)")
print(t[t.uc].groupby(["etype", "cls"]).imp.agg(["size", "sum"]).round(3).to_string())
print(t[t.err].groupby(["mode", "fam2"]).apply(lambda x: pd.Series({"err_pts": x.imp.sum(), "unan_conf_pts": x.imp[x.uc].sum(), "share": x.imp[x.uc].sum() / x.imp.sum()})).round(3).to_string())
uw = t[t.uc].groupby("id").imp.sum().sort_values(ascending=False)
print(f"unanimous confident errors sit in {len(uw)} wells; top-10 hold {uw.head(10).sum() / uw.sum():.1%}; top-30 {uw.head(30).sum() / uw.sum():.1%}")
