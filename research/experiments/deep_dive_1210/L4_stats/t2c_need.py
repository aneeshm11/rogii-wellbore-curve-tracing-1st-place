"""L4: how much TRUE gain we need to finish ahead of a competitor on the private board with probability p, from the
private-gap distributions of t2b_teams.py (Gaussian approximation: mean E_priv_gap, SD sd_priv_gap)."""
import pandas as pd, numpy as np
from scipy import stats
t = pd.read_csv("/workspace/scratch/diag/L4_stats/t2b_teams.csv")
t = t[t.sd_team == 5.4]
rows = []
for r in t.itertuples():
    row = dict(team=r.team[:12], N_eff=r.N_eff, sd_div=r.sd_div, P_now=1 - r.P_priv_above_us)
    for p in (0.5, 0.8, 0.9):
        row[f"need_pt_p{int(100*p)}"] = max(0.0, r.E_priv_gap + r.sd_priv_gap * stats.norm.ppf(p))
    rows.append(row)
d = pd.DataFrame(rows); pd.set_option("display.width", 200)
print("SD_team 5.4 pt. P_now = probability that WE finish above that team on private with submission 15 as is.")
print(d.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
# probability of finishing 1st / top-3 with the current file, under the base scenarios (one scenario per team), Monte Carlo
base = {"#1 0.9125": (0.419, 0.399), "#2 0.9096": (0.213, 0.380), "#4 0.9068": (-0.162, 0.398), "#5 0.9061": (-0.125, 0.381),
        "#6 0.9052": (-0.195, 0.380), "#7 0.9051": (-0.333, 0.400)}
rng = np.random.default_rng(3); M = 200000
# gaps share our own private noise: draw a common 'us' term (half of each pairwise variance), the rest independent
G = np.column_stack([mu + sd / np.sqrt(2) * rng.standard_normal(M) for mu, sd in base.values()])
us_noise = rng.standard_normal(M) * np.mean([sd for _, sd in base.values()]) / np.sqrt(2)
G = G - us_noise[:, None]                    # gap_X = (X - us); 'us' noise common to all gaps
above = (G > 0).sum(1)
for add in (0.0, 0.2, 0.4, 0.6, 0.8):
    a = ((G - add) > 0).sum(1)
    print(f"true gain +{add:.1f} pt: P(1st among these 7) {np.mean(a == 0):.3f} | P(top 2) {np.mean(a <= 1):.3f} | P(top 3) {np.mean(a <= 2):.3f} | expected rank {1 + a.mean():.2f}")
