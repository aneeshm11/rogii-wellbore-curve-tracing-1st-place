"""L4 task 1: per-well SD (test-like weights), SE of the 300-well public mean around the 1,000-well test mean, and SE of
pipeline DIFFERENCES on 300 wells, from per-well official held-out scores (dec/*.parquet)."""
import numpy as np, pandas as pd
from common import *

N, n = 1000, 300
fpc_pub = (1 - n / N) / n          # Var(public mean - test mean) = fpc_pub * S^2   (random 300 of 1000, no replacement)
f_pp = 1 / n + 1 / (N - n)         # Var(public mean - private mean) = f_pp * S^2
fpc_prv = (1 - (N - n) / N) / (N - n)
print(f"factors: SE(pub-test)={np.sqrt(fpc_pub):.4f} S | SE(pub-priv)={np.sqrt(f_pp):.4f} S | SE(priv-test)={np.sqrt(fpc_prv):.4f} S")

singles = {"best15 (sub15 fusion)": "best15_f_0.35", "d10 single (sub10)": "orcb_s2_0.35", "sub9 pair c03+c04": "s2_0.35",
           "sub6 pipeline": "wide3_0.35", "c01_r3": "single_c01_r3_0.35", "c03_long": "single_c03_0.35",
           "c04_st": "single_c04_st_0.35", "c05_st": "single_c05_st_0.35", "c10_long": "single_c10_long_0.35",
           "c11_st": "single_c11_st_0.35", "g01_noaug": "single_g01_noaug_0.35", "e01_cnb (independent)": "single_e01_0.35",
           "c02_st": "single_c02_st_0.35"}
rows = []
for lab, tag in singles.items():
    s = load(tag)
    for by in ("mode", "cell"):
        tot, wit = mix_sd(s, by)
        rows.append(dict(pipeline=lab, weights=by, plain=s.mean(), rew=rw(s, by=by), sd_plain=s.std(), sd_mix=tot, sd_within=wit,
                         se_pub_test=tot * np.sqrt(fpc_pub), se_pub_test_strat=wit * np.sqrt(fpc_pub),
                         se_pub_priv=tot * np.sqrt(f_pp), se_priv_test=tot * np.sqrt(fpc_prv)))
t = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(t.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
t.to_csv("t1_levels.csv", index=False)

# per-mode SD of the best pipeline
s = load("best15_f_0.35")
print("\nbest15 per stratum: n, mean, sd")
for by in ("mode", "cell"):
    g = B12[by if by == "mode" else "cell"]
    print(s.groupby(g).agg(["count", "mean", "std"]).round(4).to_string())

# ---------------- differences ----------------
pairs = [
    # near-identical: same model, decoder / threshold / keep-drop feature tweak (same folds)
    ("near", "d10 decoder sx25", "orcb_s2_0.35", "d10_sx25_0.35"), ("near", "d10 decoder w4", "orcb_s2_0.35", "d10_w4_0.35"),
    ("near", "d10 decoder sy6", "orcb_s2_0.35", "d10_sy6_0.35"), ("near", "d10 decoder j40", "orcb_s2_0.35", "d10_j40_0.35"),
    ("near", "d10 decoder g1", "orcb_s2_0.35", "d10_g1_0.35"), ("near", "d10 decoder s10", "orcb_s2_0.35", "d10_s10_0.35"),
    ("near", "keep/drop bagging", "orcb_s2_0.35", "bag_sbag_0.35"), ("near", "keep/drop bag4", "orcb_s2_0.35", "bag_sbag4_0.35"),
    ("near", "keep/drop text feats", "orcb_s2_0.35", "text_sX_0.35"), ("near", "keep/drop tags feats", "orcb_s2_0.35", "tags_sG_0.35"),
    ("near", "keep/drop modeout", "orcb_s2_0.35", "modeout_sX_0.35"), ("near", "keep/drop chain feats", "orcb_s2_0.35", "chainf_sC_0.35"),
    ("near", "keep/drop refit other folds (chk1 c sA vs sB)", "ctrl_chk1_d10c_sA_0.35", "ctrl_chk1_d10c_sB_0.35"),
    ("near", "sub9 tau 0.35 -> 0.40", "s2_0.35", "fl_tau_0.4"), ("near", "sub9 tau 0.35 -> 0.30", "s2_0.35", "fl_tau_0.3"),
    ("near", "sub5 -> sub6 (decoder wide3)", "base_0.35", "wide3_0.35"),
    ("mid", "bundle transplant F (d10r53f sA)", "orcb_s2_0.35", "ctrl_s20s_d10r53f_sA_0.35"),
    ("mid", "bundle r51 strands (d10r51 sA)", "orcb_s2_0.35", "ctrl_s20s_d10r51_sA_0.35"),
    ("mid", "d10 single -> sub15 fusion", "orcb_s2_0.35", "best15_f_0.35"),
    ("mid", "sub9 pair -> d10 single", "s2_0.35", "orcb_s2_0.35"),
    ("lineage", "c03_long -> c04_st", "single_c03_0.35", "single_c04_st_0.35"),
    ("lineage", "c04_st vs c05_st (twins)", "single_c04_st_0.35", "single_c05_st_0.35"),
    ("lineage", "c10_long -> c11_st", "single_c10_long_0.35", "single_c11_st_0.35"),
    ("lineage", "c03_long -> c10_long", "single_c03_0.35", "single_c10_long_0.35"),
    ("lineage", "c03_long -> g01_noaug", "single_c03_0.35", "single_g01_noaug_0.35"),
    ("lineage", "c01_r3 -> c03_long", "single_c01_r3_0.35", "single_c03_0.35"),
    ("lineage", "c01_r3 -> d10", "single_c01_r3_0.35", "orcb_s2_0.35"),
    ("independent", "e01_cnb vs c03_long", "single_e01_0.35", "single_c03_0.35"),
    ("independent", "e01_cnb vs d10", "single_e01_0.35", "orcb_s2_0.35"),
    ("independent", "e01_cnb vs sub15", "single_e01_0.35", "best15_f_0.35"),
    ("independent", "c01_r3 vs sub15", "single_c01_r3_0.35", "best15_f_0.35"),
]
rows = []
for kind, lab, a, b in pairs:
    x = load(b) - load(a)
    tot, wit = mix_sd(x, "mode")
    totc, _ = mix_sd(x, "cell")
    w = weights(x.index, "mode"); mu = (w * x.values).sum()
    se_b12 = np.sqrt((w ** 2 * (x.values - mu) ** 2).sum())
    rows.append(dict(kind=kind, pair=lab, d_rew_pt=100 * mu, frac_wells_changed=(x.abs() > 1e-6).mean(), sd_mix_pt=100 * tot,
                     sd_cell_pt=100 * totc, se_b12_rw_pt=100 * se_b12,
                     se300_vs_test_pt=100 * tot * np.sqrt(fpc_pub), se300_vs_pop_pt=100 * tot / np.sqrt(n),
                     se_pub_minus_priv_pt=100 * tot * np.sqrt(f_pp)))
d = pd.DataFrame(rows)
print("\nDIFFERENCES (points; 1 pt = 0.01). sd_mix = per-well SD of the paired difference under test mode weights")
print(d.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
d.to_csv("t1_diffs.csv", index=False)
print("\nmedian by kind:")
print(d.groupby("kind")[["sd_mix_pt", "se300_vs_test_pt", "se300_vs_pop_pt", "se_pub_minus_priv_pt", "frac_wells_changed"]].median().round(3))
