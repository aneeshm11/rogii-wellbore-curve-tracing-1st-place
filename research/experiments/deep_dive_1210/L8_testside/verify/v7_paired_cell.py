"""VERIFY the q5 claim 'b12's SE for the scanned-unfamiliar cell mean is 7-9 pt, so no scanned-specific lever can be
validated on it' (light).  What matters for validating a lever is the SE of a PAIRED per-well difference on the same
wells, not the SE of the cell mean.  For existing pairs of our own pipelines (official per-well scores on b12):
per-well SD of the difference within each cell, SE of the mean paired difference, and the minimal detectable effect
(2 SE) expressed in cell points and in test-weighted points (cell share of the 1,000 test wells)."""
import numpy as np, pandas as pd
A = "/workspace/scratch/diag/L8_testside"; D = "/workspace/scratch/dec"
sv = pd.read_parquet(f"{A}/val_wells_pred.parquet"); st = pd.read_parquet(f"{A}/test_wells_pred.parquet")
cv = np.where(sv["mode"].isin(["bw", "pal"]), "scan", "rgbx") + "_" + np.where(sv.fam < 20, "unf", "fam")
ct = np.where(st["mode"].isin(["bw", "pal", "gray"]), "scan", "rgbx") + "_" + np.where(st.fam < 20, "unf", "fam")
share = pd.Series(ct).value_counts(normalize=True)
def L(t):
    return pd.read_parquet(f"{D}/{t}_0.35.parquet").s.reindex(sv.index)
pairs = [("best15_f", "ctrl_s13s_d10_s0"), ("single_c03", "single_c04_st"), ("single_c03", "single_c10_long"), ("single_c03", "single_e01"), ("bag_s0", "bag_sbag")]
rows = []
for a, b in pairs:
    dd = L(a) - L(b)
    for c in ("scan_unf", "scan_fam", "rgbx_unf", "rgbx_fam"):
        x = dd[cv == c].dropna(); se = x.std() / np.sqrt(len(x))
        rows.append((f"{a} - {b}", c, len(x), x.mean() * 100, x.std(), se * 100, 2 * se * 100, 2 * se * 100 * share[c], np.sqrt(np.var(sv.s[cv == c]) / len(x)) * 100))
r = pd.DataFrame(rows, columns=["pair", "cell", "n_b12", "mean_diff_pts", "sd_per_well", "SE_paired_pts", "MDE_cell_pts", "MDE_testweighted_pts", "SE_cell_mean_pts"])
pd.set_option("display.width", 220); print(r.round(3).to_string(index=False))
