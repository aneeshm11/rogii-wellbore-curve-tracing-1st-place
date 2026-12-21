"""L4 task 2: selection inflation of the best public score among N submissions.
Non-parametric: per-well held-out vectors of real pipeline variants (b12, official metric), centred per image mode so that
all have the SAME true score; a 1,000-well 'test' is drawn from b12 with the test mode mix (with replacement inside mode),
a random 300 of it is 'public', the rest 'private'. For N beyond the family size, synthetic variants are made by
well-wise mixing of the real centred variants (each well takes the value of a random member).
Parametric: Gaussian with the measured SDs, for the two-team comparison."""
import os
import numpy as np, pandas as pd
from common import *
rng = np.random.default_rng(20261210)
fam = {
    "near (decoder / keep-drop tweaks of d10)": ["orcb_s2_0.35", "d10_sx25_0.35", "d10_w4_0.35", "d10_sy6_0.35", "d10_j40_0.35", "d10_g1_0.35",
        "d10_s10_0.35", "d10_sy2_0.35", "d10_w2_0.35", "d10_sx75_0.35", "d10_g4_0.35", "d10_j96_0.35", "d10_s05_0.35",
        "bag_sbag_0.35", "bag_sbag4_0.35", "text_sX_0.35", "tags_sG_0.35", "modeout_sX_0.35", "chainf_sC_0.35",
        "ctrl_chk1_d10c_sA_0.35", "ctrl_chk1_d10c_sB_0.35", "ctrl_chk1_d10co_sA_0.35", "ctrl_chk1_d10co_sB_0.35", "ctrl_chk1_d10c5_sA_0.35", "ctrl_chk1_d10c5_sB_0.35"],
    "mid (bundle / fusion variants)": ["orcb_s2_0.35", "best15_f_0.35", "fsp_f0_0.35", "fsp_f1_0.35", "fsp_f2_0.35", "fsp_f3_0.35", "flag_sB_0.35",
        "flag_sF_0.35", "trf_sT_0.35", "trf_sB_0.35"] + [f"ctrl_s20s_d10r5{x}_s{y}_0.35" for x in ["1", "3", "3b", "3d", "3e", "3f", "3g"] for y in "AB"],
    "lineage (different first-stage models)": ["single_c01_r3_0.35", "single_c02_st_0.35", "single_c03_0.35", "single_c04_st_0.35", "single_c05_st_0.35",
        "single_c10_long_0.35", "single_c11_st_0.35", "single_g01_noaug_0.35", "orcb_s2_0.35", "s2_0.35", "base_0.35", "best15_f_0.35"],
}
fam["lineage + independent ConvNeXt-B"] = fam["lineage (different first-stage models)"] + ["single_e01_0.35"]
mode = B12.loc[IDS, "mode"].values
cnt = {"bw": 193, "pal": 185, "rgb": 571, "rgba": 51}       # test mix of the four modes, 1,000 wells
idx_by_mode = {m: np.where(mode == m)[0] for m in MODES}


def centred(tags):
    V = np.vstack([load(t).values for t in tags])
    base = V[0].copy()
    for m in MODES:
        j = idx_by_mode[m]
        V[:, j] = V[:, j] - V[:, j].mean(1, keepdims=True) + base[j].mean()
    return V


def draw_counts(R):
    """R draws of (public counts per b12 well, private counts per b12 well)."""
    cp = np.zeros((R, len(IDS)), np.float32); cq = np.zeros((R, len(IDS)), np.float32)
    for r in range(R):
        test = np.concatenate([rng.choice(idx_by_mode[m], size=cnt[m], replace=True) for m in MODES])
        rng.shuffle(test)
        np.add.at(cp[r], test[:300], 1); np.add.at(cq[r], test[300:], 1)
    return cp / 300, cq / 700


R = 4000
CP, CQ = draw_counts(R)
print(f"draws {R}; SD of public mean of best15 around its test mean (check vs analytic 0.0077): ", end="")
b = load("best15_f_0.35").values
pub = CP @ b; prv = CQ @ b; tst = 0.3 * pub + 0.7 * prv
print(f"{np.std(pub - tst):.4f}; SD(pub - priv) {np.std(pub - prv):.4f}")

from scipy import stats
def emax(N):  # expected max of N iid standard normals
    x = np.linspace(-8, 8, 20001); pdf = stats.norm.pdf(x); cdf = stats.norm.cdf(x)
    return float(np.trapezoid(x * N * pdf * cdf ** (N - 1), x))
print("E[max of N std normals]:", {N: round(emax(N), 3) for N in (2, 5, 10, 16, 30, 65)})

rows = []
for name, tags in fam.items():
    tags = [t for t in tags if os.path.exists(D + t + ".parquet")] if False else tags
    V = centred(tags); K = len(V)
    # mean pairwise SD of differences (test-mode mixture)
    sds = []
    for i in range(K):
        for j in range(i + 1, K):
            sds.append(mix_sd(pd.Series(V[i] - V[j], index=IDS))[0])
    sd_pair = float(np.mean(sds))
    for N in (K, 16, 30, 65):
        if N == K:
            W = V; kind = "real"
        else:
            # well-wise mixing of the real centred variants -> N synthetic variants with equal true score
            J = rng.integers(0, K, size=(N, len(IDS))); W = V[J, np.arange(len(IDS))[None, :]]; kind = "mixed"
            for m in MODES:      # re-centre after mixing: every synthetic variant has exactly the base's per-mode means
                j = idx_by_mode[m]; W[:, j] = W[:, j] - W[:, j].mean(1, keepdims=True) + V[0, j].mean()
        PUB = CP @ W.T; PRV = CQ @ W.T; TST = 0.3 * PUB + 0.7 * PRV        # R x N
        k = PUB.argmax(1); r_ = np.arange(R)
        ex_test = PUB[r_, k] - TST[r_, k]; ex_prv = PUB[r_, k] - PRV[r_, k]; sel = PUB[r_, k] - PUB.mean(1)
        # common component (team-level luck): mean public minus mean test over the N
        common = PUB.mean(1) - TST.mean(1)
        rows.append(dict(family=name, K=K, N=N, kind=kind, sd_pair_pt=100 * sd_pair,
                         gauss_vs_priv_pt=100 * sd_pair * emax(N) / np.sqrt(600), gauss_vs_test_pt=70 * sd_pair * emax(N) / np.sqrt(600),
                         excess_vs_test_pt=100 * ex_test.mean(), excess_vs_priv_pt=100 * ex_prv.mean(),
                         pure_selection_pt=100 * sel.mean(), p90_excess_vs_test_pt=100 * np.percentile(ex_test, 90),
                         sd_common_pt=100 * common.std()))
t = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
t.to_csv("t2_inflation.csv", index=False)

# ---------- spread true scores (parametric, Gaussian; idiosyncratic SD from the families above) ----------
print("\nSPREAD: N submissions with true scores T_best - delta * U(0,1) (best one exactly T_best); idiosyncratic public SD tau")
M = 200000
rows = []
for lab, sd_pair in (("near", 0.45), ("mid", 1.4), ("lineage", 3.4), ("independent", 5.4)):
    tau = sd_pair / np.sqrt(600)        # points: idiosyncratic SD of a 300-well public mean (superpopulation view, = excess vs PRIVATE)
    for N in (16, 30, 65):
        for delta in (0.0, 0.1, 0.2, 0.5, 1.0):
            T = -delta * rng.random((M, N)); T[:, 0] = 0.0
            Pb = T + tau * rng.standard_normal((M, N))
            k = Pb.argmax(1)
            rows.append(dict(diversity=lab, sd_pair_pt=sd_pair, tau_pt=tau, N=N, spread_pt=delta,
                             excess_over_best_true_pt=Pb.max(1).mean(), excess_over_selected_true_pt=(Pb.max(1) - T[np.arange(M), k]).mean(),
                             regret_pt=-T[np.arange(M), k].mean(), p_pick_best=(k == 0).mean()))
s = pd.DataFrame(rows)
print(s.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
s.to_csv("t2_spread.csv", index=False)
