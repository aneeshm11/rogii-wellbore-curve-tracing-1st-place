"""L4 task 2b: probability that a competitor's PRIVATE score exceeds ours, given public best scores and submission
histories (snapshots), under measured noise levels. Parametric Monte Carlo (Gaussian well-sum noise, CLT on 300 / 700 wells).
private_X - private_U = (pub_X - pub_U) - (u_X - u_U) - (c_X - c_U) + (c'_X - c'_U) + (u'_X - u'_U)
  c: team-level public deviation, SD(c_X - c_U) = SD_team / sqrt(300); c': same on 700 private wells
  u: selection excess of the chosen submission over its own true score (max over N_eff submissions, idiosyncratic SD
     tau = SD_div / sqrt(600), true scores spread uniformly over [best - spread, best]); u': its private counterpart."""
import numpy as np, pandas as pd
rng = np.random.default_rng(7)
M = 400000
def sel(N, sd_div, spread):
    tau = sd_div / np.sqrt(600)
    T = -spread * rng.random((M, N)); T[:, 0] = 0
    P = T + tau * rng.standard_normal((M, N)); k = P.argmax(1)
    return P[np.arange(M), k] - T[np.arange(M), k]          # excess over the selected one's own true score (pt)
US_PUB = 90.70
us = sel(6, 1.0, 0.2)       # our near-top files: subs 11-16 (fusions, near/mid diversity, true within ~0.2 pt)
teams = [  # label, public (pt), scenario list: (N_eff, sd_div, spread)  [from the snapshots; see t4_lb.log]
    ("#1 0.9125@66 (best of first 60 was 0.9047)", 91.25, [(6, 3.4, 0.2), (6, 5.4, 0.2), (6, 1.4, 0.2), (66, 5.4, 0.0)]),
    ("#2 0.9096@65 (0.9088 since sub 50)", 90.96, [(16, 1.4, 0.2), (16, 3.4, 0.2), (65, 3.4, 0.5)]),
    ("#4 0.9068@29 (0.9033 until sub 22)", 90.68, [(7, 3.4, 0.2), (7, 1.4, 0.2)]),
    ("#5 0.9061@28", 90.61, [(10, 1.4, 0.2), (10, 3.4, 0.2)]),
    ("#6 0.9052@21", 90.52, [(5, 1.4, 0.2)]),
    ("#7 0.9051@36 (0.8809 until sub 22)", 90.51, [(14, 3.4, 0.5)]),
]
rows = []
for sd_team in (4.0, 5.4, 7.0):
    for lab, pub, scen in teams:
        for (N, sdd, spr) in scen:
            uX = sel(N, sdd, spr)
            c = rng.standard_normal(M) * sd_team / np.sqrt(300); cp = rng.standard_normal(M) * sd_team / np.sqrt(700)
            upX = rng.standard_normal(M) * sdd / np.sqrt(1400); upU = rng.standard_normal(M) * 1.0 / np.sqrt(1400)
            true_gap = (pub - US_PUB) - (uX - us) - c                 # flat prior on the true gap
            priv_gap = true_gap + cp + upX - upU
            rows.append(dict(sd_team=sd_team, team=lab, N_eff=N, sd_div=sdd, spread=spr, pub_gap=pub - US_PUB,
                             E_sel_X=uX.mean(), E_sel_us=us.mean(), E_true_gap=true_gap.mean(), sd_true_gap=true_gap.std(),
                             P_true_better=(true_gap > 0).mean(), E_priv_gap=priv_gap.mean(), sd_priv_gap=priv_gap.std(),
                             P_priv_above_us=(priv_gap > 0).mean()))
t = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 45)
print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
t.to_csv("t2b_teams.csv", index=False)
# how likely is public >= 91.25 for a team whose TRUE best equals ours, under the most generous selection model?
for sd_team in (4.0, 5.4, 7.0):
    for (N, sdd, spr) in [(6, 3.4, 0.2), (6, 5.4, 0.0), (66, 5.4, 0.0), (66, 3.4, 0.0)]:
        uX = sel(N, sdd, spr); c = rng.standard_normal(M) * sd_team / np.sqrt(300)
        gap = uX - us + c      # public gap when the true gap is 0
        print(f"SD_team {sd_team} | leader N_eff {N} sd_div {sdd} spread {spr}: P(public gap >= 0.55 pt | equal true) = {(gap >= 0.55).mean():.3f}; "
              f"P(>= 0.26 pt) = {(gap >= 0.26).mean():.3f}")
