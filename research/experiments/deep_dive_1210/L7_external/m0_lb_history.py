"""L7 / M0: score / submission-count history of the current public top 12 across stored leaderboard snapshots (no names printed)."""
import pandas as pd, glob, os
files = sorted(glob.glob("/workspace/rogii/research/lb/leaderboard_*.csv")) + sorted(glob.glob("/workspace/scratch/lift/lb*/*publicleaderboard*.csv"))
cur = pd.read_csv(glob.glob("/workspace/scratch/lift/lb6/*.csv")[0]); top = cur.head(12)[["Rank", "TeamId"]]
print(cur.head(12)[["Rank", "Score", "SubmissionCount", "LastSubmissionDate"]].to_string(index=False))
for f in files:
    d = pd.read_csv(f)
    if "TeamId" not in d.columns: continue
    dd = d.set_index("TeamId")
    print(os.path.basename(f)[-32:], " ".join(f"{dd.loc[t,'Score']:.4f}/{dd.loc[t,'SubmissionCount']}" if t in dd.index else "-" for t in top.TeamId))
