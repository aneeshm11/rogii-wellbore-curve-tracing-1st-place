"""MISSED ITEM (validation-side selection): how optimistic is the held-out reweighted score of a pipeline that was picked
as the best of several variants ON b12? Bootstrap optimism (Efron): resample the 415 wells (within mode), pick the best
variant on the resample, and measure (resample score - full-sample score) of the pick; and the centred version (all
variants given equal true scores = upper bound). Decision sets are the logged choices (fuse/mval_* and dec/ files)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"; F = "/workspace/scratch/fuse/"
W = data.wells_table(); b12 = W[W.part == "b12"].set_index("id")
P = {k: v for k, v in data.TEST_MODE_P.items() if k in set(b12["mode"])}; t_ = sum(P.values()); P = {k: v / t_ for k, v in P.items()}
ids = np.array(sorted(b12.index)); mode = b12.loc[ids, "mode"].values; idx = {m: np.where(mode == m)[0] for m in P}
def ld(path): return pd.read_parquet(path)["s"].reindex(ids).values.astype(float)
sets = {
 "sub11 fusion choice (8 variants)": [F + f"mval_{x}.parquet" for x in ("d10first_all211", "d10first_all", "d12first_all211", "d11first_all211",
                                       "d11first_d11d10", "d12first_d12d10", "d12first_d12d11", "d10first_d10")],
 "sub12 five-model choice (6)": [F + f"mval_{x}.parquet" for x in ("five_21111", "five_11111", "four_e21", "four_e22", "d10_e21_e22", "three_211")],
 "sub14-16 final choice (6)": [F + f"mval_{x}.parquet" for x in ("swap", "s14", "heavy", "six", "fused", "first")],
 "bundle variant choice (14)": [D + f"ctrl_s20s_d10r5{x}_s{y}_0.35.parquet" for x in ["1", "3", "3b", "3d", "3e", "3f", "3g"] for y in "AB"],
 "d10 decoder choice (13)": [D + f"{x}_0.35.parquet" for x in ("orcb_s2", "d10_sx25", "d10_w4", "d10_sy6", "d10_j40", "d10_g1", "d10_s10", "d10_sy2",
                              "d10_w2", "d10_sx75", "d10_g4", "d10_j96", "d10_s05")],
 "first-stage model choice (9 singles)": [D + f"{x}_0.35.parquet" for x in ("orcb_s2", "single_c01_r3", "single_c02_st", "single_c03", "single_c04_st",
                                           "single_c05_st", "single_c10_long", "single_c11_st", "single_g01_noaug")],
}
rng = np.random.default_rng(17)
R = 4000
B = np.zeros((R, len(ids)), np.float32)                      # per-well weights of each resample (reweighted mean)
for m in P:
    n = len(idx[m]); j = rng.integers(0, n, size=(R, n))
    for r in range(R):
        np.add.at(B[r], idx[m][j[r]], P[m] / n)
w_full = np.zeros(len(ids))
for m in P: w_full[idx[m]] = P[m] / len(idx[m])
tot_c = tot = 0.0
for name, files in sets.items():
    V = np.vstack([ld(f) for f in files])
    full = V @ w_full
    S = B @ V.T; k = S.argmax(1); r_ = np.arange(R)
    opt = (S[r_, k] - full[k]).mean()                             # bootstrap optimism of the pick
    Vc = V.copy()
    for m in P:
        jj = idx[m]; Vc[:, jj] = Vc[:, jj] - Vc[:, jj].mean(1, keepdims=True) + V[0, jj].mean()
    Sc = B @ Vc.T; fc = Vc @ w_full; kc = Sc.argmax(1)
    optc = (Sc[r_, kc] - fc[kc]).mean()
    tot += opt; tot_c += optc
    print(f"{name:38s}: full-sample best {100*full.max():.2f} (pick {files[int(full.argmax())].split('/')[-1][:28]}), spread {100*(full.max()-full.min()):.2f} pt | "
          f"bootstrap optimism of the pick {100*opt:+.3f} pt | if all equal {100*optc:+.3f} pt")
print(f"sum over these 6 decisions: {100*tot:+.3f} pt (equal-truth bound {100*tot_c:+.3f} pt)")
