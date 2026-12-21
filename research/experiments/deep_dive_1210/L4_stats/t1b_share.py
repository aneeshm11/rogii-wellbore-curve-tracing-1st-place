"""L4: where the variance of the test-mode-reweighted held-out estimate comes from (b12 has 31 1-bit and 25 palette
wells carrying 37.6 % of the test weight)."""
import numpy as np, pandas as pd
from common import *
mode = B12.loc[IDS, "mode"].values
w = weights(by="mode")
print("weight per well relative to an rgb well:", {m: round(float(w[mode == m][0] / w[mode == 'rgb'][0]), 2) for m in MODES})
rows = []
for lab, a, b in (("level: sub15", None, "best15_f_0.35"), ("d10 -> sub15", "orcb_s2_0.35", "best15_f_0.35"),
                  ("sub9 -> d10", "s2_0.35", "orcb_s2_0.35"), ("c03 -> c04_st", "single_c03_0.35", "single_c04_st_0.35"),
                  ("bundle F", "orcb_s2_0.35", "ctrl_s20s_d10r53f_sA_0.35"), ("keep/drop bagging", "orcb_s2_0.35", "bag_sbag_0.35")):
    x = load(b) if a is None else load(b) - load(a)
    v = x.values; mu = (w * v).sum(); contrib = w ** 2 * (v - mu) ** 2
    # per-mode variance contribution of the stratified estimator: p_m^2 * var_m / n_m
    var_m = {m: PM[m] ** 2 * v[mode == m].var(ddof=1) / (mode == m).sum() for m in MODES}
    tot = sum(var_m.values())
    row = dict(item=lab, rew_pt=100 * mu, se_rew_pt=100 * np.sqrt(tot))
    row.update({f"var_share_{m}": var_m[m] / tot for m in MODES})
    # SE if b12 had the TEST mode counts at the same total (415) vs if bw/pal had 4x more wells
    alt = sum(PM[m] ** 2 * v[mode == m].var(ddof=1) / (415 * PM[m]) for m in MODES)
    alt4 = sum(PM[m] ** 2 * v[mode == m].var(ddof=1) / ((mode == m).sum() * (4 if m in ("bw", "pal") else 1)) for m in MODES)
    row["se_if_test_mix_415_pt"] = 100 * np.sqrt(alt); row["se_if_4x_bw_pal_pt"] = 100 * np.sqrt(alt4)
    rows.append(row)
t = pd.DataFrame(rows); pd.set_option("display.width", 220)
print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
t.to_csv("t1b_share.csv", index=False)
