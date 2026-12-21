"""L4 task 4: leaderboard forensics over the six public-board snapshots (team names never printed; teams are labelled by
their rank on the latest snapshot). Reads the csv inside each snapshot zip (no extraction)."""
import zipfile, glob, io, os
import numpy as np, pandas as pd
from scipy import stats
snaps = []
for d in sorted(glob.glob("/workspace/scratch/lift/lb*")):
    z = zipfile.ZipFile(f"{d}/rogii-2-wellbore-curve-tracing.zip")
    nm = z.namelist()[0]
    t = pd.read_csv(io.BytesIO(z.read(nm)))
    t = t[["Rank", "TeamId", "Score", "SubmissionCount", "LastSubmissionDate"]].copy()
    t["snap"] = nm.split("publicleaderboard-")[1].replace(".csv", "")
    snaps.append(t)
L = pd.concat(snaps)
order = sorted(L.snap.unique())
last = L[L.snap == order[-1]].sort_values("Rank")
lab = {tid: f"R{r}" for tid, r in zip(last.TeamId, last.Rank)}
OURS = 17495602
print("snapshots:", order)
for s in order:
    t = L[L.snap == s].sort_values("Score", ascending=False)
    sc = t.Score.values
    print(f"\n{s}: teams {len(t)} | top10 {np.round(sc[:10], 4).tolist()} | #>=0.90 {int((sc >= 0.90).sum())} #>=0.905 {int((sc >= 0.905).sum())} "
          f"#>=0.91 {int((sc >= 0.91).sum())} | median {np.median(sc):.4f} | p90 {np.percentile(sc, 90):.4f}")
    top = t.head(12)
    print("   top12 (score, n_subs, ours):", [(round(a, 4), int(b), "US" if c == OURS else "") for a, b, c in zip(top.Score, top.SubmissionCount, top.TeamId)])
# trajectories of the latest top 15
piv_s = L.pivot_table(index="TeamId", columns="snap", values="Score")
piv_n = L.pivot_table(index="TeamId", columns="snap", values="SubmissionCount")
print("\nTRAJECTORIES (latest top 15 + us): score@n_subs per snapshot")
for tid in list(last.TeamId[:15]) + ([OURS] if OURS not in list(last.TeamId[:15]) else []):
    cells = []
    for s in order:
        sc = piv_s.loc[tid, s] if tid in piv_s.index else np.nan
        n = piv_n.loc[tid, s] if tid in piv_n.index else np.nan
        cells.append("    -    " if np.isnan(sc) else f"{sc:.4f}@{int(n)}")
    print(f"{lab[tid]:>4} {'US' if tid == OURS else '  '} " + "  ".join(cells))
# score vs submission count
for s in [order[0], order[-1]]:
    t = L[L.snap == s]
    for k in (10, 25, 50, 100, len(t)):
        tt = t.sort_values("Score", ascending=False).head(k)
        r = stats.spearmanr(tt.Score, tt.SubmissionCount)
        print(f"{s} top{k}: median subs {tt.SubmissionCount.median():.0f} mean {tt.SubmissionCount.mean():.1f} | spearman(score, subs) {r.correlation:+.3f} p {r.pvalue:.3g}")
    # binned
    t = t.copy(); t["bin"] = pd.cut(t.SubmissionCount, [0, 5, 10, 20, 40, 60, 1000])
    print(t.groupby("bin", observed=True).Score.agg(["count", "median", "max"]).round(4).to_string())
# movement between consecutive snapshots: teams that improved, size of improvements, subs used
print("\nMOVES between snapshots (teams in the top 30 of the later snapshot):")
for a, b in zip(order[:-1], order[1:]):
    A = L[L.snap == a].set_index("TeamId"); B = L[L.snap == b].set_index("TeamId")
    topB = B.sort_values("Score", ascending=False).head(30).index
    rows = []
    for tid in topB:
        if tid in A.index:
            rows.append((lab.get(tid, "?"), A.Score[tid], B.Score[tid], int(A.SubmissionCount[tid]), int(B.SubmissionCount[tid])))
        else:
            rows.append((lab.get(tid, "?"), np.nan, B.Score[tid], 0, int(B.SubmissionCount[tid])))
    r = pd.DataFrame(rows, columns=["team", "s_a", "s_b", "n_a", "n_b"]); r["dn"] = r.n_b - r.n_a; r["ds"] = r.s_b - r.s_a
    imp = r[(r.ds > 0)]
    print(f"{a} -> {b}: top30 teams improving {len(imp)}, new {int(r.s_a.isna().sum())}, subs used by top30 {int(r.dn.sum())}; "
          f"improvements (pt): {sorted(np.round(100 * imp.ds.values, 2).tolist(), reverse=True)[:12]}")
    big = r[(r.ds >= 0.001) | r.s_a.isna()].sort_values("s_b", ascending=False).head(10)
    print("   ", [(x.team, None if np.isnan(x.s_a) else round(x.s_a, 4), round(x.s_b, 4), x.n_a, x.n_b) for x in big.itertuples()])
L.assign(team=L.TeamId.map(lambda x: lab.get(x, "other")), us=L.TeamId == OURS).drop(columns=["TeamId"]).to_csv(
    "/workspace/scratch/diag/L4_stats/lb_anon.csv", index=False)
