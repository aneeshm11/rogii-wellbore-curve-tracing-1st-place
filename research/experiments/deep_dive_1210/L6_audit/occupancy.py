#!/usr/bin/env python
"""L6 audit: per-card occupancy (union of job intervals) inside the GPU grant windows recorded in research_log.md.

Grant windows (UTC) transcribed from the log (line refs in comments). Jobs from gpu_segments.csv (gpu_hours.py) plus
three GPU jobs without run logs, timed from the log text: text reader (GPU 0, 12-08 06:57-08:01, line 2890),
ribbon/colour inference passes (~0.5 h, lines 2563, 2700-2721, 2793), zoomed dump (counted in segments).
"""
import os
import pandas as pd

OUT = os.path.dirname(os.path.abspath(__file__))
T = lambda s: pd.Timestamp(s, tz="UTC")
grants = [  # (gpu, start, end, ref)
    ("3", "2026-12-04 06:52", "2026-12-04 22:56", "l.232, l.1017"),
    ("4", "2026-12-04 06:52", "2026-12-04 22:56", "l.232, l.1017"),
    ("2", "2026-12-04 10:25", "2026-12-04 12:00", "l.475, l.574"),
    ("0", "2026-12-06 13:18", "2026-12-07 05:10", "l.1075, l.1627"),
    ("1", "2026-12-06 18:25", "2026-12-07 05:58", "l.1383, l.1706"),
    ("1", "2026-12-07 07:30", "2026-12-08 06:49", "l.1786, l.2823"),
    ("2", "2026-12-07 09:50", "2026-12-08 05:22", "l.1893, l.2723"),
    ("2", "2026-12-08 05:53", "2026-12-08 06:49", "l.2761, l.2823"),
    ("0", "2026-12-08 06:49", "2026-12-08 08:44", "l.2825, l.2972"),
]
seg = pd.read_csv(os.path.join(OUT, "gpu_segments.csv"), parse_dates=["start", "end"])
seg["gpu"] = seg["gpu"].astype(str)
extra = pd.DataFrame([
    dict(run="textread", kind="infer", gpu="0", start=T("2026-12-08 06:57"), end=T("2026-12-08 08:01")),
])
seg = pd.concat([seg, extra], ignore_index=True)
seg["start"] = pd.to_datetime(seg["start"], utc=True, format="mixed"); seg["end"] = pd.to_datetime(seg["end"], utc=True, format="mixed")


def union(iv):
    iv = sorted(iv)
    out = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


rows = []
for g, a, b, ref in grants:
    a, b = T(a), T(b)
    jobs = [(max(s, a), min(e, b)) for s, e, gg in zip(seg.start, seg.end, seg.gpu) if gg == g and e > a and s < b]
    u = union(jobs)
    busy = sum((y - x).total_seconds() for x, y in u) / 3600
    tot = (b - a).total_seconds() / 3600
    # idle gaps > 20 min
    gaps = []
    t = a
    for x, y in u:
        if (x - t).total_seconds() > 1200:
            gaps.append(f"{t:%m-%d %H:%M}-{x:%H:%M}")
        t = max(t, y)
    if (b - t).total_seconds() > 1200:
        gaps.append(f"{t:%m-%d %H:%M}-{b:%H:%M}")
    rows.append(dict(gpu=g, start=a, end=b, granted_h=round(tot, 2), busy_h=round(busy, 2), util=round(busy / tot, 3),
                     idle_gaps=";".join(gaps), ref=ref))
df = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
print(df.to_string(index=False))
print("granted card-hours %.1f, busy (union) %.1f, utilisation %.3f" % (df.granted_h.sum(), df.busy_h.sum(), df.busy_h.sum() / df.granted_h.sum()))
first = T("2026-12-04 06:52"); now = T("2026-12-10 15:07"); dl = T("2026-12-20 23:00")
print("calendar hours since first GPU job: %.1f ; busy card-hours: %.1f" % ((now - first).total_seconds() / 3600, df.busy_h.sum()))
print("hours left to the deadline: %.1f -> card-hours with 1/2/3 cards: %.0f / %.0f / %.0f" % (((dl - now).total_seconds() / 3600,) + tuple(k * (dl - now).total_seconds() / 3600 for k in (1, 2, 3))))
df.to_csv(os.path.join(OUT, "occupancy.csv"), index=False)
