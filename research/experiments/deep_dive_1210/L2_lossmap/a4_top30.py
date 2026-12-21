"""L2 lens, items 4-5: test-weighted loss contribution per b12 well (official per-well score of submission 15, weight =
test share of its (mode x fam) cell / b12 wells in the cell), dominant cause per well from the fused oracle ladder,
and the blocks (decisions / tracing / coverage) on the test-weighted scale by mode and familiarity."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L2_lossmap")
from common import *
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 30)
v = pd.read_parquet(f"{OUT}/perwell_b12.parquet")
w = pd.read_parquet(f"{OUT}/w_test_fam5.parquet").w_test
pf = pd.read_parquet(f"{OUT}/ladder_pw_fused.parquet")
lw = pd.read_parquet(f"{OUT}/ladder_f/ladder_f_0.35.parquet")
v = v.join(w).join(pf.add_prefix("L_"))
v["cell_n"] = v.groupby(["mode", "fam"], observed=True).s.transform("size")
v["tw_loss"] = v.w_test * v.loss * 100                       # pts of the predicted TEST loss carried by this well
v["pw_loss"] = v.loss / len(v) * 100                         # pts of the plain b12 loss
# ladder blocks per well (sequential): decisions = selection - base, tracing = sel+geo - selection, coverage = cover
v["B_dec"] = v["L_selection"] - v["L_base"]; v["B_trc"] = v["L_sel+geo"] - v["L_selection"]; v["B_cov"] = v["L_sel+geo+cover"] - v["L_sel+geo"]
v["B_res"] = 1 - v["L_sel+geo+cover"]
# individual repairs (alone) for the cause label
cls = {"xleak": "L_-xleak", "off": "L_-off", "dup": "L_-dup", "partial": "L_-partial", "dropped": "L_+dropped", "tracing": "L_geometry"}
for k, c in cls.items():
    v["g_" + k] = v[c] - v["L_base"]
v["g_coverage"] = v["B_cov"]
gcols = ["g_" + k for k in list(cls) + ["coverage"]]
v["cause"] = v[gcols].idxmax(axis=1).str[2:]
v.loc[v[gcols].max(axis=1) <= 1e-6, "cause"] = "none"
v["cause_share"] = v[gcols].max(axis=1) / v[gcols].clip(lower=0).sum(axis=1).replace(0, np.nan)
# window-level counts for the description
wc = lw.groupby("id")[["n_g", "n_e", "fp_xleak", "fp_off", "fp_dup", "fp_partial", "fn_dropped", "fn_nocand"]].sum()
v = v.join(wc)
tot = v.tw_loss.sum()
print(f"predicted test loss (mode x fam5) {tot:.3f} pts -> score {1 - tot / 100:.4f} | plain b12 loss {v.pw_loss.sum():.3f}")
top = v.sort_values("tw_loss", ascending=False)
print(f"top-10 wells hold {top.tw_loss.head(10).sum():.2f} pts ({top.tw_loss.head(10).sum() / tot:.1%}); top-30 {top.tw_loss.head(30).sum():.2f} pts ({top.tw_loss.head(30).sum() / tot:.1%})"
      f" | of the plain loss the same top-30 hold {top.pw_loss.head(30).sum() / v.pw_loss.sum():.1%}")
cols = ["mode", "fam", "fam_n", "cell_n", "W", "nwin", "n_curves", "s", "tw_loss", "pw_loss", "cause", "cause_share", "l_geo", "l_miss", "l_spur",
        "B_dec", "B_trc", "B_cov", "fp_off", "fp_xleak", "fp_dup", "fp_partial", "fn_dropped", "fn_nocand", "n_g"]
print(top[cols].head(30).round(3).to_string())
top[cols].head(60).to_csv(f"{OUT}/top_wells_testweighted.csv")
print("\ncause of the top-30 (count, pts of test loss):")
print(top.head(30).groupby("cause").tw_loss.agg(["size", "sum"]).round(3).to_string())
print("\ncause over ALL wells, test-weighted pts (loss of each well attributed to its dominant cause):")
print(v.groupby("cause").tw_loss.agg(["size", "sum"]).sort_values("sum", ascending=False).round(3).to_string())

# ---- blocks on the test-weighted scale by mode x fam ----
def blocks(key):
    g = v.groupby(key, observed=True)
    o = pd.DataFrame({"b12_wells": g.size(), "test_share": g.w_test.sum(), "mean_s": g.s.mean(),
                      "loss_pts": g.apply(lambda x: (x.w_test * x.loss).sum() * 100),
                      "dec_pts": g.apply(lambda x: (x.w_test * x.B_dec).sum() * 100), "trc_pts": g.apply(lambda x: (x.w_test * x.B_trc).sum() * 100),
                      "cov_pts": g.apply(lambda x: (x.w_test * x.B_cov).sum() * 100),
                      "dropped_alone": g.apply(lambda x: (x.w_test * x.g_dropped).sum() * 100), "off_alone": g.apply(lambda x: (x.w_test * x.g_off).sum() * 100),
                      "xleak_alone": g.apply(lambda x: (x.w_test * x.g_xleak).sum() * 100), "partial_alone": g.apply(lambda x: (x.w_test * x.g_partial).sum() * 100),
                      "dup_alone": g.apply(lambda x: (x.w_test * x.g_dup).sum() * 100), "zero_wells": g.s.apply(lambda x: int((x < 1e-9).sum()))})
    o.loc["TOTAL"] = o.sum(numeric_only=True); o.loc["TOTAL", "mean_s"] = np.nan
    o["<10 wells"] = np.where(o.b12_wells < 10, "THIN", "")
    return o


v["fam2"] = np.where(v.fam_n < 20, "unfam<20", "fam>=20")
print("\n== TEST-weighted blocks by mode (pts of the predicted test score; ladder path) ==")
print(blocks("mode").round(3).to_string())
print("\n== TEST-weighted blocks by familiarity (2 bins) ==")
print(blocks("fam2").round(3).to_string())
print("\n== TEST-weighted blocks by mode x familiarity (2 bins) ==")
print(blocks(["mode", "fam2"]).round(3).to_string())
print("\n== TEST-weighted blocks by mode x familiarity (5 bins) ==")
print(blocks(["mode", "fam"]).round(3).to_string())
# leverage: how much of the test-weighted estimate rests on single wells
v["lev"] = v.w_test / (1 / len(v))
print("\nleverage (test weight / plain weight): ", v.lev.describe().round(2).to_dict())
print("wells with leverage >= 3:", int((v.lev >= 3).sum()), "| they hold", f"{v.loc[v.lev >= 3, 'w_test'].sum():.1%}", "of the test weight")
# zero wells on the test scale
z = v[v.s < 1e-9]
print("\nzero-score wells on the TEST scale:"); print(z[["mode", "fam", "cell_n", "W", "nwin", "n_curves", "tw_loss", "pw_loss", "cause"]].round(3).to_string())
print(f"zero wells hold {z.tw_loss.sum():.2f} pts of the predicted test loss ({z.tw_loss.sum() / tot:.1%})")
v.to_parquet(f"{OUT}/perwell_b12_full.parquet")
