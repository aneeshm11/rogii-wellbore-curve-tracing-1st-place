"""L4: top-k public scores over time (12-04 and 12-06 from research_log.md lines 31-32 and 1076; the rest from the six
snapshot csv files), and per-day rates."""
import zipfile, glob, io
import numpy as np, pandas as pd
rows = [("2026-12-04T04:45", 274, [0.9053, 0.9029, 0.9020, 0.9017, 0.8997, 0.8990, 0.8954, 0.8952, 0.8922, 0.8903]),
        ("2026-12-06T13:20", 321, [0.9079, 0.9053, 0.9033, 0.9029, 0.9025, 0.9014, 0.8995, 0.8990, 0.8971, 0.8965])]
for d in sorted(glob.glob("/workspace/scratch/lift/lb*")):
    z = zipfile.ZipFile(f"{d}/rogii-2-wellbore-curve-tracing.zip"); nm = z.namelist()[0]
    t = pd.read_csv(io.BytesIO(z.read(nm))); t = t[t.Rank > 0]
    rows.append((nm.split("publicleaderboard-")[1][:16], len(t), sorted(t.Score.values, reverse=True)[:10]))
out = pd.DataFrame([dict(when=w, teams=n, top1=s[0], top2=s[1], top3=s[2], top5=s[4], top10=s[9]) for w, n, s in rows])
out["when"] = pd.to_datetime(out.when)
print(out.to_string(index=False))
dt = (out.when.iloc[-1] - out.when.iloc[0]).total_seconds() / 86400
for c in ("top1", "top3", "top5", "top10"):
    print(f"{c}: {out[c].iloc[0]:.4f} -> {out[c].iloc[-1]:.4f} = {100*(out[c].iloc[-1]-out[c].iloc[0]):+.2f} pt in {dt:.1f} days ({100*(out[c].iloc[-1]-out[c].iloc[0])/dt:+.3f} pt/day)")
out.to_csv("/workspace/scratch/diag/L4_stats/topk_time.csv", index=False)
