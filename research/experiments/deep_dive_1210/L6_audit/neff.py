#!/usr/bin/env python
"""L6 audit: effective sample size of the test-mode-reweighted b12 estimator, and board-level resolution
(300 public wells drawn with the test mode mix), from the per-well scores of submission 15 and paired differences."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"
w = data.wells_table().set_index("id"); b = w[w.part == "b12"]
P = data.TEST_MODE_P
mode = b["mode"]; n_m = mode.value_counts(); wt = np.array([P[m] / n_m[m] for m in mode]); wt /= wt.sum()
print("b12 modes", n_m.to_dict(), "| n_eff of reweighted mean = %.0f (plain 415)" % (1 / (wt ** 2).sum()))
s = pd.read_parquet(D + "best15_f_0.35.parquet").s.reindex(b.index)
# SD of one well's score under the test mode mix (mixture over modes)
sd_mode = s.groupby(mode).std(); mu_mode = s.groupby(mode).mean()
var_mix = sum(P[m] * (sd_mode[m] ** 2 + (mu_mode[m] - sum(P[k] * mu_mode[k] for k in mu_mode.index) / sum(P[k] for k in mu_mode.index)) ** 2) for m in mu_mode.index) / sum(P[m] for m in mu_mode.index)
print("per-well SD under the test mix %.3f -> SE of a 300-well board score %.2f pt, of a 700-well private score %.2f pt, of public-minus-private %.2f pt" % (
    np.sqrt(var_mix), np.sqrt(var_mix / 300) * 100, np.sqrt(var_mix / 700) * 100, np.sqrt(var_mix / 300 + var_mix / 700) * 100))
for lab, fa, fb in [("lineage twins c04 vs c05", "single_c04_st_0.35.parquet", "single_c05_st_0.35.parquet"),
                    ("d10 single vs fusion 15", "ctrl_s13s_d10_s0_0.35.parquet", "best15_f_0.35.parquet"),
                    ("independent S vs B", "single_c03_0.35.parquet", "single_e01_0.35.parquet")]:
    a = pd.read_parquet(D + fa).s.reindex(b.index); c = pd.read_parquet(D + fb).s.reindex(b.index); d = c - a
    v = sum(P[m] * d[mode == m].var() for m in n_m.index) / sum(P[m] for m in n_m.index)
    se = np.sqrt(v / 300) * 100
    # expected max-inflation of K variants with independent public noise of SD se/sqrt(2)
    rng = np.random.default_rng(0)
    def emax(k):
        return rng.standard_normal((20000, k)).max(1).mean()
    print(f"{lab:28s} per-well SD of difference {np.sqrt(v)*100:.2f} pt -> board SE of the difference {se:.3f} pt, MDE80 {2.8*se:.2f} pt; "
          f"selection inflation of the best of K equal variants: K=16 {emax(16)*se/np.sqrt(2):.2f}, K=66 {emax(66)*se/np.sqrt(2):.2f} pt")
