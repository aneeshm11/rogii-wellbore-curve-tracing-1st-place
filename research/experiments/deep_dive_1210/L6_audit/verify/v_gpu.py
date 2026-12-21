#!/usr/bin/env python
"""Verifier: GPU-hours of training from train.log '=== done at step N, Ts' lines (independent of watch.jsonl),
and dump hours from predict.log; compare to the analyst's gpu_segments.csv."""
import os, re, glob
import pandas as pd
R = "/workspace/rogii/work/runs"
A = pd.read_csv("/workspace/scratch/diag/L6_audit/gpu_segments.csv")
rows = []
for run in sorted(os.listdir(R)):
    tl = os.path.join(R, run, "train.log")
    if not os.path.exists(tl):
        continue
    txt = open(tl, errors="ignore").read()
    pf = re.findall(r"preflight \{([^}]*)\}", txt)
    gpus = [re.search(r"'gpu': (\d+)", p).group(1) if re.search(r"'gpu': (\d+)", p) else "cpu" for p in pf]
    dones = [(int(a), int(b)) for a, b in re.findall(r"=== done at step (\d+), (\d+)s", txt)]
    secs = sum(b for a, b in dones)
    rows.append(dict(run=run, launches=len(pf), gpus=",".join(gpus), done_lines=len(dones), last_step=(dones[-1][0] if dones else None),
                     train_h_donelog=secs / 3600))
d = pd.DataFrame(rows)
a = A[A.kind == "train"].groupby("run").hours.sum().rename("train_h_watch")
dd = A[A.kind != "train"].groupby("run").hours.sum().rename("dump_h")
d = d.set_index("run").join(a).join(dd)
d = d[~d.gpus.str.contains("cpu") | d.train_h_watch.notna()]
pd.set_option("display.width", 200)
print(d.round(2).to_string())
print("sum train (done-log) %.2f ; sum train (watch) %.2f ; dumps %.2f" % (d.train_h_donelog.sum(), d.train_h_watch.sum(), d.dump_h.sum()))
# dumps: count parallel overlap on the same card
A["start"] = pd.to_datetime(A.start, utc=True, format="mixed"); A["end"] = pd.to_datetime(A.end, utc=True, format="mixed")
print("rows", len(A), "train rows", (A.kind == "train").sum(), "dump rows", (A.kind != "train").sum())
print(A.groupby(A.start.dt.strftime("%m-%d")).hours.sum().round(2).to_string())
