"""Verify L7-F5/F6 from the stored leaderboard snapshots (no names printed).
(a) history of the current top-12 (score / submissions / member count) across snapshots;
(b) teams >= 0.90 now; (c) leader's jump: was it a team merge (member count change)?
(d) noise: correct SD of (public gap - private gap) for a 300/700 split, P(leader truly ahead) under several assumptions,
    including the cross-team winner's curse (Tweedie / empirical-Bayes shrinkage from the density of public scores)."""
import glob, os, numpy as np, pandas as pd
from scipy.stats import norm, gaussian_kde
files = sorted(glob.glob("/workspace/rogii/research/lb/leaderboard_*.csv")) + sorted(glob.glob("/workspace/scratch/lift/lb*/*publicleaderboard*.csv"))
cur = pd.read_csv(glob.glob("/workspace/scratch/lift/lb6/*.csv")[0])
cur["nmem"] = cur.TeamMemberUserNames.fillna("").astype(str).str.count(",") + 1
top = cur.head(12).TeamId.tolist()
print("current top 12 (rank, score, subs, members):"); print(cur.head(12)[["Rank", "Score", "SubmissionCount", "nmem"]].to_string(index=False))
for f in files:
    d = pd.read_csv(f)
    if "TeamId" not in d.columns: continue
    d["nmem"] = d.TeamMemberUserNames.fillna("").astype(str).str.count(",") + 1 if "TeamMemberUserNames" in d.columns else -1
    dd = d.drop_duplicates("TeamId").set_index("TeamId")
    print(os.path.basename(f)[-30:], " ".join(f"{dd.loc[t,'Score']:.4f}/{dd.loc[t,'SubmissionCount']}/{dd.loc[t,'nmem']}" if t in dd.index else "-" for t in top[:4]))
print("\nteams on the board: %d ; >= 0.90: %d ; >= 0.905: %d ; median %.4f" % (len(cur), (cur.Score >= 0.90).sum(), (cur.Score >= 0.905).sum(), cur.Score.median()))
s = np.sort(cur.Score.values)[::-1]
print("top-15 public scores:", np.round(s[:15], 4).tolist(), "SD of top 15 %.2f pt" % (s[:15].std() * 100))
# (d) noise model. Per-well SD of the difference between independent pipelines: 0.070 (research log line 1641/1519).
print("\nSD of gap estimates for per-well SD of difference sd_d (pt):")
for sd_d in (5.0, 7.0):
    print(f"  sd_d {sd_d}: public mean vs infinite population {sd_d/np.sqrt(300):.2f} | public vs full-1000 mean {sd_d*np.sqrt(1/300-1/1000):.2f} | public gap - private gap {sd_d*np.sqrt(1/300+1/700):.2f}")
gap = (s[0] - 0.9070) * 100
print(f"observed public gap leader - us: {gap:.2f} pt")
for infl in (0.0, 0.1, 0.2):
    for sd in (0.40, 0.48):
        print(f"  net selection inflation {infl:.1f}, SD {sd:.2f}: P(leader ahead on private) = {norm.cdf((gap - infl) / sd):.3f}")
# cross-team winner's curse: Tweedie E[mu|X] = X + sig^2 d/dX log f(X); f = KDE of the public scores of the top teams.
# team-specific public noise SD sig = sd_pair/sqrt(2) (sd_pair = 0.40 pt between two independent pipelines).
sig = 0.40 / np.sqrt(2) / 100
X = cur.Score.values; X = X[X > 0.85]
for bw in (0.002, 0.003, 0.004):
    kde = gaussian_kde(X, bw_method=bw / X.std(ddof=1))
    def dlog(x, h=2e-4): return (np.log(kde(x + h)) - np.log(kde(x - h))) / (2 * h)
    m_lead = s[0] + sig ** 2 * dlog(s[0])[0]; m_us = 0.9070 + sig ** 2 * dlog(0.9070)[0]
    m_2 = s[1] + sig ** 2 * dlog(s[1])[0]
    print(f"  Tweedie (KDE bw {bw*100:.1f} pt, sig {sig*100:.2f} pt): posterior mean leader {m_lead:.4f} (shrink {(s[0]-m_lead)*100:.2f} pt), 2nd {m_2:.4f} (shrink {(s[1]-m_2)*100:.2f}), us {m_us:.4f} (shrink {(0.9070-m_us)*100:.2f}) -> lead {100*(m_lead-m_us):+.2f} pt; P(ahead) ~ {norm.cdf((m_lead-m_us)/ (np.sqrt(2)*sig)):.2f}")
