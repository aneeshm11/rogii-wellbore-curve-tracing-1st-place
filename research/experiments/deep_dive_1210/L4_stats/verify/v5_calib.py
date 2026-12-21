"""VERIFY L4-F5 / F6: calibration history. Board and held-out numbers copied from research_log.md (checked line by line:
531-560, 796-845, 946-1010, 1291-1296, 1536-1545, 1597, 1697-1699, 2185-2200, 2464, 2613-2625, 2802-2812, 2938-2966).
New here: (1) the expected SD of every step's residual (board change - held-out change) from per-well files where they
exist (fuse/mval_* mapped by their held-out score, see v0_fusemap.log), analogues where not; (2) a chi-square test of
whether the residuals are SMALLER than the noise model allows; (3) correlation without the two large early steps;
(4) the sub10 -> sub11 'surprise' with sub11's own per-well file."""
import sys
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"; F = "/workspace/scratch/fuse/"
W = data.wells_table(); b12 = W[W.part == "b12"].set_index("id")
P = {k: v for k, v in data.TEST_MODE_P.items() if k in set(b12["mode"])}; t_ = sum(P.values()); P = {k: v / t_ for k, v in P.items()}
ids = np.array(sorted(b12.index)); mode = b12.loc[ids, "mode"].values
n_m = pd.Series(mode).value_counts().to_dict(); w = np.array([P[m] / n_m[m] for m in mode]); w /= w.sum()
def ld(path): return pd.read_parquet(path)["s"].reindex(ids).values.astype(float)
def rw(x): return float(sum(P[m] * x[mode == m].mean() for m in P))
def mixsd(x): mu = (w * x).sum(); return float(np.sqrt((w * (x - mu) ** 2).sum()))
def se_b12(x): return float(np.sqrt(sum(P[m] ** 2 * x[mode == m].var(ddof=1) / (mode == m).sum() for m in P)))

H = pd.DataFrame([(1, 0.8808, 0.8711, 0.8718), (2, 0.8900, 0.8777, 0.8779), (3, 0.9026, 0.8920, 0.8913), (4, 0.9077, 0.8970, 0.8952),
                  (5, 0.9094, 0.8981, 0.8957), (6, 0.9107, 0.8994, 0.8969), (8, 0.9124, 0.9012, 0.8983), (9, 0.9128, 0.9017, 0.8990),
                  (10, 0.9159, 0.9043, 0.9017), (11, 0.9166, 0.9057, 0.9049), (12, 0.9167, 0.9058, 0.9049), (13, 0.9174, 0.9068, 0.9053),
                  (14, 0.9187, 0.9078, 0.9065), (15, 0.9193, 0.9080, 0.9070), (16, 0.9192, 0.9078, 0.9067)], columns=["sub", "plain", "rew", "board"])
r = stats.linregress(H.rew, H.board)
print(f"board = {r.intercept:.4f} + {r.slope:.3f} (SE {r.stderr:.3f}) * rew ; resid SD {100*np.std(H.board - r.intercept - r.slope*H.rew, ddof=2):.3f} pt")
o = 100 * (H.board - H.rew)
print("offsets board - rew (pt):", dict(zip(H["sub"], o.round(2))))
print(f"  subs 1-3 {o[:3].mean():+.3f} | 4-10 {o[3:9].mean():+.3f} (SD {o[3:9].std():.3f}) | 11-16 {o[9:].mean():+.3f} (SD {o[9:].std():.3f})")
tot_rew = 100 * (H.rew.iloc[-1] - H.rew.iloc[0]); tot_b = 100 * (H.board.iloc[-1] - H.board.iloc[0])
print(f"total change sub1 -> sub16: held-out {tot_rew:+.2f} pt, board {tot_b:+.2f} pt, ratio {tot_b/tot_rew:.3f}")
dl = pd.DataFrame({"from": H["sub"].values[:-1], "to": H["sub"].values[1:], "d_rew": 100 * np.diff(H.rew), "d_board": 100 * np.diff(H.board)})
dl["resid"] = dl.d_board - dl.d_rew
# expected SD of the residual per step: sqrt(sd_mix^2/300 + se_b12^2) from per-well files, or analogue (ESTIMATED)
files = {9: D + "s2_0.35.parquet", 10: D + "orcb_s2_0.35.parquet", 11: F + "mval_three_211.parquet", 12: F + "mval_five_21111.parquet",
         13: D + "fsp_f0_0.35.parquet", 14: F + "mval_s14.parquet", 15: F + "mval_swap.parquet", 16: F + "mval_fused.parquet",
         5: D + "base_0.35.parquet", 6: D + "wide3_0.35.parquet"}
chk = {9: (0.9128, 0.9017), 10: (0.9159, 0.9043), 11: (0.9166, 0.9057), 12: (0.9167, 0.9058), 13: (0.9174, 0.9068), 14: (0.9187, 0.9078),
       15: (0.9193, 0.9080), 16: (0.9192, 0.9078), 5: (0.9094, 0.8981), 6: (0.9107, 0.8994)}
X = {k: ld(v) for k, v in files.items()}
for k, x in X.items():
    print(f"  per-well file for sub {k}: {x.mean():.4f} / {rw(x):.4f}  (log {chk[k][0]:.4f} / {chk[k][1]:.4f})")
analog = {(1, 2): (2.0, 0.12, "mid analogue: keep/drop stage added (sd 2.0 pt, b12 SE 0.12)"),
          (2, 3): (3.8, 0.23, "lineage analogue c03->c04 (sd 3.8, SE 0.23)"), (3, 4): (3.8, 0.23, "lineage analogue"),
          (4, 5): (3.1, 0.17, "lineage analogue sub9->d10 (sd 3.1, SE 0.17)"), (6, 8): (0.35, 0.02, "decoder-shift analogue"),
          (8, 9): (0.10, 0.005, "log: paired SE 0.00005")}
sd_l, src = [], []
for a, b in zip(dl["from"], dl["to"]):
    if a in X and b in X:
        x = X[b] - X[a]; sd_l.append(np.sqrt(mixsd(x) ** 2 / 300 + se_b12(x) ** 2) * 100); src.append(f"per-well (sd {100*mixsd(x):.2f}, b12 SE {100*se_b12(x):.3f})")
    else:
        s, se, why = analog[(a, b)]; sd_l.append(np.sqrt(s ** 2 / 300 + se ** 2)); src.append("ESTIMATED " + why)
dl["exp_sd"] = sd_l; dl["z"] = dl.resid / dl.exp_sd; dl["source"] = src
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)
print(dl.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
chi = float((dl.z ** 2).sum()); k = len(dl)
print(f"\nchi2 = {chi:.2f} on {k} steps; P(chi2 <= observed) = {stats.chi2.cdf(chi, k):.4f} (small = residuals TOO small for the noise model)")
big = dl.exp_sd >= 0.12
chi_b = float((dl.z[big] ** 2).sum())
print(f"steps with expected SD >= 0.12 pt: {int(big.sum())}; chi2 {chi_b:.2f}; P(chi2 <= obs) = {stats.chi2.cdf(chi_b, int(big.sum())):.4f}; "
      f"RMS resid {np.sqrt((dl.resid[big]**2).mean()):.3f} vs RMS expected {np.sqrt((dl.exp_sd[big]**2).mean()):.3f} pt")
m = dl["from"] >= 3
print(f"corr(d_rew, d_board) all {np.corrcoef(dl.d_rew, dl.d_board)[0,1]:.3f}; without steps 1->2, 2->3: {np.corrcoef(dl.d_rew[m], dl.d_board[m])[0,1]:.3f}")
# sub10 -> sub11 surprise with sub11's own per-well file
x = X[11] - X[10]
e = np.sqrt(mixsd(x) ** 2 / 300 + se_b12(x) ** 2)
print(f"\nsub10 -> sub11: held-out diff {100*rw(x):+.3f} pt, per-well SD {100*mixsd(x):.2f} pt, board-side SE {100*mixsd(x)/np.sqrt(300):.3f}, "
      f"b12 SE {100*se_b12(x):.3f}, residual +0.18 -> z = {0.18/(100*e):.2f}")
x = X[11] - X[9]
print(f"(sub9 -> sub11 for reference: per-well SD {100*mixsd(x):.2f} pt)")
