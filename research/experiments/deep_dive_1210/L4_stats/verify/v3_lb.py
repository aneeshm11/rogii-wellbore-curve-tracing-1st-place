"""VERIFY L4-F3 (trajectory) and L4-F8 (board movement) from the raw snapshot files. Team names are never read into
the output; teams are labelled by their rank on the latest snapshot. Rank-0 rows (non-ranked entries) are dropped."""
import glob, io, zipfile
import numpy as np, pandas as pd
from scipy import stats
snaps = []
for d in sorted(glob.glob("/workspace/scratch/lift/lb*")):
    z = zipfile.ZipFile(f"{d}/rogii-2-wellbore-curve-tracing.zip"); nm = z.namelist()[0]
    t = pd.read_csv(io.BytesIO(z.read(nm)), usecols=["Rank", "TeamId", "Score", "SubmissionCount", "LastSubmissionDate"])
    # cross-check with the extracted csv when present
    c = glob.glob(f"{d}/*.csv")
    if c:
        t2 = pd.read_csv(c[0], usecols=["Rank", "TeamId", "Score", "SubmissionCount"])
        assert len(t2) == len(t) and np.allclose(t2.sort_values("TeamId").Score.values, t.sort_values("TeamId").Score.values)
    t["snap"] = nm.split("publicleaderboard-")[1].replace(".csv", "")
    snaps.append(t)
L = pd.concat(snaps); L = L[L.Rank > 0]
order = sorted(L.snap.unique()); last = L[L.snap == order[-1]].sort_values("Rank")
lab = {tid: r for tid, r in zip(last.TeamId, last.Rank)}
US = last[(last.Score == 0.9070) & (last.SubmissionCount == 16)].TeamId.values
assert len(US) == 1; US = US[0]
print("snapshots", order)
S = L.pivot_table(index="TeamId", columns="snap", values="Score"); N = L.pivot_table(index="TeamId", columns="snap", values="SubmissionCount")
print("\ntrajectories (latest rank: score@subs per snapshot; last submission time)")
for tid in last.TeamId[:16]:
    cells = [("   -    " if np.isnan(S.loc[tid, s]) else f"{S.loc[tid, s]:.4f}@{int(N.loc[tid, s])}") for s in order]
    print(f"#{lab[tid]:>2}{' US' if tid == US else '   '} " + " ".join(cells) + f" | last sub {last.set_index('TeamId').LastSubmissionDate[tid]}")
for s in order:
    sc = np.sort(L[L.snap == s].Score.values)[::-1]
    print(f"{s}: ranked teams {len(sc)} top1 {sc[0]:.4f} top3 {sc[2]:.4f} top5 {sc[4]:.4f} top10 {sc[9]:.4f} | >=0.90 {(sc >= 0.90).sum()} >=0.905 {(sc >= 0.905).sum()}")
a, b = order[-2], order[-1]
A = L[L.snap == a].set_index("TeamId"); B = L[L.snap == b].set_index("TeamId")
top30 = B.sort_values("Score", ascending=False).head(30).index
imp = [t for t in top30 if t in A.index and B.Score[t] > A.Score[t]]
used = sum(int(B.SubmissionCount[t] - A.SubmissionCount.get(t, 0)) for t in top30)
print(f"\n{a} -> {b} ({(pd.Timestamp(b) - pd.Timestamp(a)).total_seconds()/86400:.2f} days): top-30 teams improving {len(imp)}, submissions used by the top 30 {used}")
for t in sorted(imp, key=lambda t: -(B.Score[t] - A.Score[t]))[:8]:
    print(f"   #{lab[t]}: {A.Score[t]:.4f}@{int(A.SubmissionCount[t])} -> {B.Score[t]:.4f}@{int(B.SubmissionCount[t])} (+{100*(B.Score[t]-A.Score[t]):.2f} pt, {int(B.SubmissionCount[t]-A.SubmissionCount[t])} subs)")
for k in (25, 50):
    tt = B.sort_values("Score", ascending=False).head(k); r = stats.spearmanr(tt.Score, tt.SubmissionCount)
    print(f"latest top{k}: spearman(score, subs) {r.correlation:+.3f} p {r.pvalue:.3g}")
r = stats.spearmanr(B.Score, B.SubmissionCount); print(f"latest all: {r.correlation:+.3f}")
# per-team improvement per submission (top 30 of the latest snapshot, between the first and last snapshot)
F = L[L.snap == order[0]].set_index("TeamId")
rows = []
for t in top30:
    if t in F.index:
        rows.append((lab[t], F.Score[t], B.Score[t], int(F.SubmissionCount[t]), int(B.SubmissionCount[t])))
r = pd.DataFrame(rows, columns=["rank", "s0", "s1", "n0", "n1"]); r["dpt"] = 100 * (r.s1 - r.s0); r["dn"] = r.n1 - r.n0
print("\nfirst -> last snapshot, top-30 teams present in both:", len(r), "| median gain", round(r.dpt.median(), 3), "pt | median subs used", r.dn.median())
print("gain >= 0.5 pt:", int((r.dpt >= 0.5).sum()), "teams; with <= 7 subs:", int(((r.dpt >= 0.5) & (r.dn <= 7)).sum()))
