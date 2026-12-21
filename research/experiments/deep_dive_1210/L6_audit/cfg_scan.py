#!/usr/bin/env python
"""L6 audit: which first-stage hyperparameters were ever varied? Scans runs/*/cfg.json (read-only)."""
import json, os, sys
from collections import defaultdict

R = "/workspace/rogii/work/runs"
vals = defaultdict(dict)
runs = sorted(d for d in os.listdir(R) if os.path.exists(f"{R}/{d}/cfg.json"))


def flat(d, p=""):
    out = {}
    for k, v in d.items():
        kk = f"{p}{k}"
        if isinstance(v, dict) and k not in ("ribbon",):
            out.update(flat(v, kk + "."))
        else:
            out[kk] = json.dumps(v)[:70]
    return out


for r in runs:
    try:
        c = json.load(open(f"{R}/{r}/cfg.json"))
    except Exception:
        continue
    for k, v in flat(c).items():
        vals[k][r] = v

main = [r for r in runs if r[:1] in "acdegirtx" and not r.startswith(("d10c", "d10r", "dry", "zz", "d01"))]
print("runs considered:", len(runs))
for k in sorted(vals):
    distinct = defaultdict(list)
    for r, v in vals[k].items():
        distinct[v].append(r)
    if len(distinct) == 1:
        v = next(iter(distinct))
        print(f"CONST {k:34s} ({len(vals[k])} runs) = {v}")
for k in sorted(vals):
    distinct = defaultdict(list)
    for r, v in vals[k].items():
        distinct[v].append(r)
    if len(distinct) > 1:
        print(f"VAR   {k:34s} " + " || ".join(f"{v}: {','.join(rs[:6])}{'...' if len(rs) > 6 else ''}" for v, rs in sorted(distinct.items())))
