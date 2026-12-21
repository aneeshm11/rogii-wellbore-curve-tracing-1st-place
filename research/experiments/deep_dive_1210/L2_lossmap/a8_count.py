"""L2 lens: read count_oracle.parquet - global threshold curve, per-well / per-window best-threshold oracles, count oracle
(top n_g by score), against the ladder's base / selection oracle. Plain, mode-reweighted and TEST (mode x fam) weights."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L2_lossmap")
from common import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
c = pd.read_parquet(f"{OUT}/count_oracle.parquet")
lw = pd.read_parquet(f"{OUT}/ladder_f/ladder_f_0.35.parquet")[["id", "ya", "base", "selection", "sel+geo", "sel+geo+cover"]]
c = c.merge(lw, on=["id", "ya"], how="left")
v = pd.read_parquet(f"{OUT}/perwell_b12_full2.parquet")
TAUS = [x for x in c.columns if x.startswith("tau_")]
pw = c.groupby("id")[TAUS + ["topk", "topk_tau", "base", "selection", "sel+geo"]].mean()
pw["best_tau_well"] = pw[TAUS].max(axis=1)
pw["best_tau_name"] = pw[TAUS].idxmax(axis=1)
cw = c.copy(); cw["best_win"] = cw[TAUS].max(axis=1)
pw["best_tau_window"] = cw.groupby("id").best_win.mean()
pw = pw.join(v[["mode", "fam", "fam_n", "w_test"]])
wm = pw["mode"].map(lambda m: data.TEST_MODE_P[m]) / pw.groupby("mode")["mode"].transform("size"); wm /= wm.sum()
wp = pd.Series(1 / len(pw), index=pw.index)
cols = TAUS + ["topk", "topk_tau", "best_tau_well", "best_tau_window", "base", "selection", "sel+geo"]
out = pd.DataFrame({nm: (pw[cols].mul(ww, axis=0)).sum() for nm, ww in (("plain", wp), ("mode-rew", wm), ("TEST mode x fam", pw.w_test))})
print("== levels (ladder path; base = tau 0.35) =="); print(out.round(4).to_string())
print("\n== gains over tau 0.35 (pts) =="); print(((out - out.loc["tau_0.35"]) * 100).round(2).loc[["tau_0.25", "tau_0.3", "tau_0.4", "tau_0.5", "topk", "topk_tau", "best_tau_well", "best_tau_window", "selection"]].to_string())
# by mode x fam2 on the test scale
pw["fam2"] = np.where(pw.fam_n < 20, "unfam", "fam")
g = pw.groupby(["mode", "fam2"])
tab = pd.DataFrame({"wells": g.size(), "test_w": g.w_test.sum()})
for col in ["tau_0.35", "topk", "best_tau_well", "best_tau_window", "selection"]:
    tab[col] = g.apply(lambda x: (x[col] * x.w_test).sum() / x.w_test.sum())
for col in ["topk", "best_tau_well", "selection"]:
    tab[f"gain_{col}_testpts"] = g.apply(lambda x: ((x[col] - x["tau_0.35"]) * x.w_test).sum() * 100)
print("\n== by mode x familiarity (TEST weights inside; gains in pts of the predicted test score) =="); print(tab.round(4).to_string())
print("\nper-well best threshold (distribution over wells):", pw.best_tau_name.str[4:].astype(float).describe().round(3).to_dict())
print(pw.best_tau_name.value_counts().sort_index().to_string())
# how concentrated is the per-well-threshold gain?
gtw = ((pw.best_tau_well - pw["tau_0.35"]) * pw.w_test * 100).sort_values(ascending=False)
print(f"\nper-well best-tau gain (test pts) {gtw.sum():.3f}; top-10 wells {gtw.head(10).sum():.3f}; wells with gain > 1 pt of their own score: {int(((pw.best_tau_well - pw['tau_0.35']) > 0.01).sum())}")
print(gtw.head(10).round(3).to_dict())
# count-oracle gain concentration
gk = ((pw.topk - pw["tau_0.35"]) * pw.w_test * 100).sort_values(ascending=False)
print(f"count-oracle gain (test pts) {gk.sum():.3f}; top-10 wells {gk.head(10).sum():.3f}; wells where count oracle HURTS: {int((gk < -0.001).sum())} ({gk[gk < 0].sum():.3f} pts)")
pw.to_parquet(f"{OUT}/count_oracle_pw.parquet")
