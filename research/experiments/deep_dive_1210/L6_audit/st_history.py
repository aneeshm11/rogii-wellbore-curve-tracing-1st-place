#!/usr/bin/env python
"""L6 audit: like-for-like paired reads of the self-training lever across its history (existing per-well official
scores in /workspace/scratch/dec/, same 415 held-out wells, own second stage per pipeline).
Prints plain and reweighted paired difference +- SE, the z value, and the MDE80 of that comparison, overall and on
the groups where the effect was expected to live (unfamiliar < 20 same-(W, mode) training wells; palette; 1-bit)."""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data

D = "/workspace/scratch/dec/"
w = data.wells_table().set_index("id")
tr = w[w.part != "b12"]
fam = tr.groupby(["W", "mode"]).size()
b = w[w.part == "b12"].copy()
b["fam"] = [int(fam.get((r.W, r.mode), 0)) for r in b.itertuples()]
P = data.TEST_MODE_P


def rd(f):
    return pd.read_parquet(D + f).s


def pair(fa, fb, lab):
    a, c = rd(fa), rd(fb)
    ids = a.index.intersection(c.index)
    d = (c - a)[ids]
    mode = b["mode"].reindex(ids)
    n_m = mode.value_counts()
    wt = np.array([P[m] / n_m[m] for m in mode]); wt /= wt.sum()
    dm = float((d * wt).sum()); sew = float(np.sqrt((wt ** 2 * (d - dm) ** 2).sum()))
    line = f"{lab:46s} plain {d.mean()*100:+.3f} +- {d.std()/np.sqrt(len(d))*100:.3f} | rw {dm*100:+.3f} +- {sew*100:.3f} (z {dm/sew:+.1f}, MDE80 {2.8*sew*100:.2f})"
    for g, m in (("unfam", b.fam.reindex(ids) < 20), ("pal", mode == "pal"), ("bw", mode == "bw")):
        dd = d[m.values]
        line += f" | {g} {dd.mean()*100:+.2f}+-{dd.std()/np.sqrt(len(dd))*100:.2f}"
    print(line)


cands = [
    ("single_c01_r3_0.35.parquet", "single_c02_st_0.35.parquet", "12-04 c02_st (8k self-train) vs c01_r3"),
    ("single_c03_0.35.parquet", "single_c04_st_0.35.parquet", "12-04 c04_st (2.4k) vs c03_long"),
    ("single_c03_0.35.parquet", "single_c05_st_0.35.parquet", "12-06 c05_st (3k, carve) vs c03_long"),
    ("single_c10_long_0.35.parquet", "single_c11_st_0.35.parquet", "12-07 c11_st (2.4k) vs c10_long"),
    ("single_c04_st_0.35.parquet", "d10_base_0.35.parquet", "12-07 d10 (15k long) vs c04_st"),
    ("single_c03_0.35.parquet", "d10_base_0.35.parquet", "12-07 d10 vs c03_long (two ST steps)"),
    ("single_c03_0.35.parquet", "single_c10_long_0.35.parquet", "12-07 c10_long (+24k supervised) vs c03"),
]
for fa, fb, lab in cands:
    if os.path.exists(D + fa) and os.path.exists(D + fb):
        pair(fa, fb, lab)
    else:
        print("missing", fa, fb)
for f in ("d10_base_0.35.parquet", "ctrl_s13s_d10_s0_0.35.parquet", "single_c04_st_0.35.parquet", "single_c03_0.35.parquet"):
    s = rd(f)
    mode = b["mode"].reindex(s.index); n_m = mode.value_counts(); wt = np.array([P[m] / n_m[m] for m in mode]); wt /= wt.sum()
    print(f"{f:34s} plain {s.mean():.4f} rw {float((s*wt).sum()):.4f}")
