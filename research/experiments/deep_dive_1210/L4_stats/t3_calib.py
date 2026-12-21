"""L4 task 3: calibration history (public board vs held-out reweighted), offset stability, and the expected private
score of submission 15. Submission numbers are copied from progress/research_log.md (SUBMISSION entries)."""
import numpy as np, pandas as pd
from scipy import stats
from common import *
H = pd.DataFrame([
    # sub, local plain, local reweighted, local mode x fam (if logged), board, log line
    (1, 0.8808, 0.8711, np.nan, 0.8718, 549), (2, 0.8900, 0.8777, 0.8727, 0.8779, 549), (3, 0.9026, 0.8920, 0.8881, 0.8913, 827),
    (4, 0.9077, 0.8970, np.nan, 0.8952, 956), (5, 0.9094, 0.8981, 0.8940, 0.8957, 994), (6, 0.9107, 0.8994, np.nan, 0.8969, 1291),
    (8, 0.9124, 0.9012, np.nan, 0.8983, 1597), (9, 0.9128, 0.9017, 0.8963, 0.8990, 1697), (10, 0.9159, 0.9043, 0.8993, 0.9017, 2049),
    (11, 0.9166, 0.9057, 0.9004, 0.9049, 2185), (12, 0.9167, 0.9058, np.nan, 0.9049, 2464), (13, 0.9174, 0.9068, np.nan, 0.9053, 2613),
    (14, 0.9187, 0.9078, np.nan, 0.9065, 2802), (15, 0.9193, 0.9080, np.nan, 0.9070, 2938), (16, 0.9192, 0.9078, np.nan, 0.9067, 2958)],
    columns=["sub", "plain", "rew", "modefam", "board", "logline"])
b15 = load("best15_f_0.35"); d10 = load("orcb_s2_0.35")
H.loc[H["sub"] == 15, "modefam"] = rw(b15, by="cell"); H.loc[H["sub"] == 10, "modefam_chk"] = rw(d10, by="cell")
H["off_rew"] = H.board - H.rew; H["off_plain"] = H.board - H.plain; H["off_mf"] = H.board - H.modefam
pd.set_option("display.width", 220)
print(H.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(f"\nmode x fam check: d10 {rw(d10, by='cell'):.4f} (log 0.8993), best15 {rw(b15, by='cell'):.4f}")
o = H.off_rew
print(f"offset board - reweighted: all {o.mean()*100:+.3f} pt (SD {o.std()*100:.3f}); subs 1-3 {o[:3].mean()*100:+.3f}; 4-10 {o[3:9].mean()*100:+.3f} "
      f"(SD {o[3:9].std()*100:.3f}); 11-16 {o[9:].mean()*100:+.3f} (SD {o[9:].std()*100:.3f})")
print(f"offset board - plain: {H.off_plain.mean()*100:+.3f} pt; board - mode x fam (where logged): {H.off_mf.dropna().round(4).tolist()}")
r = stats.linregress(H.rew, H.board)
print(f"board = {r.intercept:.4f} + {r.slope:.3f} * rew  (slope SE {r.stderr:.3f}), residual SD {np.std(H.board - r.intercept - r.slope * H.rew, ddof=2)*100:.3f} pt")
# deltas between consecutive submissions
H2 = H[H["sub"] != 7].reset_index(drop=True)
dl = pd.DataFrame({"from": H2["sub"][:-1].values, "to": H2["sub"][1:].values, "d_rew_pt": 100 * np.diff(H2.rew), "d_board_pt": 100 * np.diff(H2.board)})
dl["resid_pt"] = dl.d_board_pt - dl.d_rew_pt
print("\nconsecutive deltas (pt):"); print(dl.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
print(f"residual SD {dl.resid_pt.std():.3f} pt, mean {dl.resid_pt.mean():+.3f}; corr(d_rew, d_board) {np.corrcoef(dl.d_rew_pt, dl.d_board_pt)[0,1]:.3f}")
# expected residual SD for measured pairs: board SE of a paired difference on 300 public wells (sd/sqrt(300), superpop) + b12 SE
for lab, a, bb in (("sub5->sub6", "base_0.35", "wide3_0.35"), ("sub9->sub10", "s2_0.35", "orcb_s2_0.35"), ("sub10->sub15", "orcb_s2_0.35", "best15_f_0.35")):
    x = load(bb) - load(a); sd, _ = mix_sd(x); w = weights(); mu = (w * x.values).sum(); se_b12 = np.sqrt((w ** 2 * (x.values - mu) ** 2).sum())
    print(f"{lab}: per-well SD {100*sd:.2f} pt -> SE board diff {100*sd/np.sqrt(300):.3f} pt, SE b12 diff {100*se_b12:.3f} pt, "
          f"expected resid SD {100*np.sqrt(sd**2/300 + se_b12**2):.3f} pt")

# ---------- expected private score of submission 15 ----------
S_mode, _ = mix_sd(b15, "mode"); S_cell, _ = mix_sd(b15, "cell")
w = weights(by="mode"); seH_mode = np.sqrt((w ** 2 * (b15.values - rw(b15)) ** 2).sum())
w = weights(by="cell"); seH_cell = np.sqrt((w ** 2 * (b15.values - rw(b15, by="cell")) ** 2).sum())
P15 = 0.9070
print(f"\nS (per-well SD, test mix) mode {S_mode:.4f} cell {S_cell:.4f}; SE of held-out reweighted level: mode {seH_mode:.4f}, mode x fam {seH_cell:.4f}")
for lab, Hm, seH, S in (("mode-only held-out", rw(b15), seH_mode, S_mode), ("mode x familiarity held-out", rw(b15, by="cell"), seH_cell, S_cell),
                         ("public score only (flat prior)", np.nan, np.inf, S_mode)):
    sP = S / np.sqrt(300)                  # public mean around the superpopulation mean
    prec = (0 if not np.isfinite(seH) else 1 / seH ** 2) + 1 / sP ** 2
    mu = ((0 if not np.isfinite(seH) else Hm / seH ** 2) + P15 / sP ** 2) / prec
    sd_mu = np.sqrt(1 / prec); sd_Q = np.sqrt(sd_mu ** 2 + S ** 2 / 700)
    print(f"{lab:32s}: H {Hm:.4f} (SE {seH:.4f}) | E[private] {mu:.4f}, SD {sd_Q:.4f} -> 80% interval [{mu - 1.2816*sd_Q:.4f}, {mu + 1.2816*sd_Q:.4f}]"
          f" | implied public luck {100*(P15-mu):+.2f} pt")
H.to_csv("t3_history.csv", index=False)
