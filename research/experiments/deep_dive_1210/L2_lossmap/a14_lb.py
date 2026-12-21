"""L2 lens: leaderboard snapshot summary (scores and submission counts only; no team names)."""
import pandas as pd, glob
f = sorted(glob.glob('/workspace/scratch/lift/lb6/*.csv'))[-1]
d = pd.read_csv(f, encoding='utf-8-sig')[['Rank','Score','SubmissionCount','LastSubmissionDate']]
print(len(d), 'teams'); print(d.head(15).to_string(index=False))
print('quantiles of score:', d.Score.quantile([.5,.75,.9,.95,.99]).round(4).to_dict())
print('teams >= 0.90:', int((d.Score>=0.90).sum()), '| >= 0.89:', int((d.Score>=0.89).sum()), '| >= 0.88:', int((d.Score>=0.88).sum()))
