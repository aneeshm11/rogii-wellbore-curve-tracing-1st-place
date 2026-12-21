"""VERIFY L4-F2: selection inflation of the best public score of N equal-true-score files.
Independent code: (1) pairwise per-well SD of the analyst's families under the test-mode mixture; (2) the exact Gaussian
answer for exchangeable files, E[excess vs private] = sd_pair/sqrt(600) * E[max of N std normals];
(3) a superpopulation bootstrap with the REAL (per-mode centred) variant vectors for N = K (no synthetic mixing), public =
300 wells drawn with the test mode counts, private = 700 independent draws; (4) the same for a real 'heterogeneous' set
(near-duplicates mixed with lineage models) to show how much clustering of files lowers the inflation."""
import sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"
W = data.wells_table(); b12 = W[W.part == "b12"].set_index("id")
P = {k: v for k, v in data.TEST_MODE_P.items() if k in set(b12["mode"])}; t_ = sum(P.values()); P = {k: v / t_ for k, v in P.items()}
ids = np.array(sorted(b12.index)); mode = b12.loc[ids, "mode"].values
n_m = pd.Series(mode).value_counts().to_dict(); w = np.array([P[m] / n_m[m] for m in mode]); w /= w.sum()
idx = {m: np.where(mode == m)[0] for m in P}
def ld(tag): return pd.read_parquet(D + tag + ".parquet")["s"].reindex(ids).values.astype(float)
def mixsd(x): mu = (w * x).sum(); return float(np.sqrt((w * (x - mu) ** 2).sum()))
def emax(N):
    x = np.linspace(-9, 9, 40001); return float(np.trapezoid(x * N * stats.norm.pdf(x) * stats.norm.cdf(x) ** (N - 1), x))
fam = {
 "near": ["orcb_s2_0.35", "d10_sx25_0.35", "d10_w4_0.35", "d10_sy6_0.35", "d10_j40_0.35", "d10_g1_0.35", "d10_s10_0.35", "d10_sy2_0.35",
          "d10_w2_0.35", "d10_sx75_0.35", "d10_g4_0.35", "d10_j96_0.35", "d10_s05_0.35", "bag_sbag_0.35", "bag_sbag4_0.35", "text_sX_0.35",
          "tags_sG_0.35", "modeout_sX_0.35", "chainf_sC_0.35", "ctrl_chk1_d10c_sA_0.35", "ctrl_chk1_d10c_sB_0.35", "ctrl_chk1_d10co_sA_0.35",
          "ctrl_chk1_d10co_sB_0.35", "ctrl_chk1_d10c5_sA_0.35", "ctrl_chk1_d10c5_sB_0.35"],
 "mid": ["orcb_s2_0.35", "best15_f_0.35", "fsp_f0_0.35", "fsp_f1_0.35", "fsp_f2_0.35", "fsp_f3_0.35", "flag_sB_0.35", "flag_sF_0.35", "trf_sT_0.35",
         "trf_sB_0.35"] + [f"ctrl_s20s_d10r5{x}_s{y}_0.35" for x in ["1", "3", "3b", "3d", "3e", "3f", "3g"] for y in "AB"],
 "lineage": ["single_c01_r3_0.35", "single_c02_st_0.35", "single_c03_0.35", "single_c04_st_0.35", "single_c05_st_0.35", "single_c10_long_0.35",
             "single_c11_st_0.35", "single_g01_noaug_0.35", "orcb_s2_0.35", "s2_0.35", "base_0.35", "best15_f_0.35"],
}
fam["lineage+e01"] = fam["lineage"] + ["single_e01_0.35"]
rng = np.random.default_rng(99)
cnt_pub = {"bw": 58, "pal": 55, "rgb": 172, "rgba": 15}; cnt_prv = {"bw": 135, "pal": 130, "rgb": 399, "rgba": 36}
R = 6000
def draw(cnt):
    C = np.zeros((R, len(ids)), np.float32)
    for m, c in cnt.items():
        j = rng.integers(0, len(idx[m]), size=(R, c)); jj = idx[m][j]
        for r in range(R):
            np.add.at(C[r], jj[r], 1)
    return C / sum(cnt.values())
CP = draw(cnt_pub); CQ = draw(cnt_prv)
rows = []
for name, tags in fam.items():
    V = np.vstack([ld(t) for t in tags])
    for m in P:  # centre per mode on the first member's mode mean: all files have the same true (test-mix) score
        j = idx[m]; V[:, j] = V[:, j] - V[:, j].mean(1, keepdims=True) + V[0, j].mean()
    K = len(V)
    sdp = np.array([mixsd(V[i] - V[j]) for i in range(K) for j in range(i + 1, K)])
    PUB = CP @ V.T; PRV = CQ @ V.T
    k = PUB.argmax(1); r_ = np.arange(R)
    ex = PUB[r_, k] - PRV[r_, k]
    g = {N: 100 * sdp.mean() * emax(N) / np.sqrt(600) for N in (K, 6, 16, 30, 65)}
    rows.append(dict(family=name, K=K, sd_pair_mean=100 * sdp.mean(), sd_pair_min=100 * sdp.min(), sd_pair_max=100 * sdp.max(),
                     boot_real_K=100 * ex.mean(), boot_se=100 * ex.std() / np.sqrt(R), gauss_K=g[K], gauss6=g[6], gauss16=g[16], gauss30=g[30], gauss65=g[65]))
t = pd.DataFrame(rows); pd.set_option("display.width", 220)
print("excess of the selected file's public over its private score (pt); equal true scores")
print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("E[max N std normals]:", {N: round(emax(N), 3) for N in (6, 16, 30, 65)})
print("independent diversity (sd_pair 5.4 pt) Gaussian:", {N: round(5.4 * emax(N) / np.sqrt(600), 3) for N in (6, 16, 30, 65)})
