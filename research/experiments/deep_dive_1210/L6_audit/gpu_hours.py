#!/usr/bin/env python
"""L6 audit: GPU-hours used per run (training + inference dumps) from run logs.

Training: absolute unix timestamps in runs/<run>/watch.jsonl (sampled every 30 s); segments split at gaps > 10 min.
          GPU id from the 'preflight' lines of train.log (one per launch, in order).
Inference: runs/<run>/pred_*/predict.log '=== done N windows in Ts' (+ end clock time); date from dir mtime.
           Dumps without predict.log (substituted dumps built on CPU, rib/*) are counted separately by file mtimes.
Output: per-run table + per-day totals -> gpu_hours.csv / gpu_segments.csv in this directory.
"""
import os, re, json, glob, datetime as dt
import pandas as pd

R = "/workspace/rogii/work/runs"
OUT = os.path.dirname(os.path.abspath(__file__))
UTC = dt.timezone.utc

rows = []
for run in sorted(os.listdir(R)):
    d = os.path.join(R, run)
    w = os.path.join(d, "watch.jsonl")
    tl = os.path.join(d, "train.log")
    if os.path.exists(w) and os.path.exists(tl):
        ts = []
        gpu_used = []
        with open(w) as f:
            for line in f:
                try:
                    j = json.loads(line)
                except Exception:
                    continue
                ts.append(j["t"]); gpu_used.append(j.get("gpu_used_gb"))
        gpus = re.findall(r"preflight \{[^}]*'gpu': (\d+)", open(tl, errors="ignore").read())
        cpu_only = "gpu" not in open(tl, errors="ignore").read().split("preflight", 1)[-1][:300]
        segs = []
        if ts:
            s0 = ts[0]; prev = ts[0]
            for t in ts[1:]:
                if t - prev > 600:
                    segs.append((s0, prev)); s0 = t
                prev = t
            segs.append((s0, prev))
        dones = re.findall(r"=== done at step (\d+), (\d+)s", open(tl, errors="ignore").read())
        for i, (a, b) in enumerate(segs):
            g = gpus[i] if i < len(gpus) else (gpus[-1] if gpus else "cpu")
            rows.append(dict(run=run, kind="train", seg=i, gpu=g,
                             start=dt.datetime.fromtimestamp(a, UTC), end=dt.datetime.fromtimestamp(b, UTC),
                             hours=(b - a) / 3600.0,
                             steps=(dones[i][0] if i < len(dones) else None)))
    # inference dumps with predict.log
    for p in sorted(glob.glob(os.path.join(d, "pred_*"))):
        lg = os.path.join(p, "predict.log")
        if not os.path.exists(lg):
            continue
        txt = open(lg, errors="ignore").read()
        m = re.findall(r"(\d\d:\d\d:\d\d) === done (\d+) windows in (\d+)s", txt)
        g = re.findall(r"preflight \{[^}]*'gpu': (\d+)", txt)
        if not m:
            continue
        clock, nwin, secs = m[-1]
        # date: use mtime of predict.log, set clock
        mt = dt.datetime.fromtimestamp(os.path.getmtime(lg), UTC)
        hh, mm, ss = map(int, clock.split(":"))
        end = mt.replace(hour=hh, minute=mm, second=ss, microsecond=0)
        if end > mt + dt.timedelta(minutes=5):
            end -= dt.timedelta(days=1)
        rows.append(dict(run=run, kind="dump:" + os.path.basename(p), seg=0, gpu=(g[-1] if g else "?"),
                         start=end - dt.timedelta(seconds=int(secs)), end=end, hours=int(secs) / 3600.0,
                         steps=int(nwin)))

df = pd.DataFrame(rows)
df = df[df.gpu != "cpu"]
df["day"] = df.start.dt.strftime("%m-%d")
df.to_csv(os.path.join(OUT, "gpu_segments.csv"), index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(df.sort_values("start")[["run", "kind", "gpu", "start", "end", "hours", "steps"]].to_string(index=False))
print()
print("Total GPU-hours (training):", round(df[df.kind == "train"].hours.sum(), 2))
print("Total GPU-hours (dumps with logs):", round(df[df.kind != "train"].hours.sum(), 2))
print()
print(df.groupby(["day", "kind" if False else df.kind.str.startswith("dump")]).hours.sum().round(2))
print()
print(df.groupby("day").hours.sum().round(2))
print()
# per run: total hours
agg = df.groupby("run").hours.sum().sort_values(ascending=False).round(2)
print(agg.to_string())
agg.to_csv(os.path.join(OUT, "gpu_hours.csv"))
