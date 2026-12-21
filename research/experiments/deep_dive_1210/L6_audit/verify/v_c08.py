#!/usr/bin/env python
"""Verifier: c07_sc / c08_scbw / c03_long single pipelines (chk1 harness, 12-07), raw (prob@0.6) and with second stage
(s2@0.35), paired per well by group. Reads per-well official scores written by dec_eval (tags L6v_chk1_*)."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"
w = data.wells_table().set_index("id"); tr = w[w.part != "b12"]
fam = tr.groupby(["W", "mode"]).size()
b = w[w.part == "b12"].copy(); b["fam"] = [int(fam.get((r.W, r.mode), 0)) for r in b.itertuples()]
P = data.TEST_MODE_P
def rd(t): return pd.read_parquet(D + t).s.reindex(b.index)
def rw(d):
    mode = b["mode"]; n = mode.value_counts(); wt = np.array([P[m] / n[m] for m in mode]); wt /= wt.sum()
    dm = float((d * wt).sum()); se = float(np.sqrt((wt ** 2 * (d - dm) ** 2).sum())); return dm, se
groups = {"unfam<20": b.fam < 20, "fam>=20": b.fam >= 20, "W<=1024": b.W <= 1024, "pal": b["mode"] == "pal", "bw": b["mode"] == "bw",
          "rgb>1500": (b["mode"] == "rgb") & (b.W > 1500)}
for kind, tau in (("prob", "0.6"), ("s2", "0.35")):
    for A, B in (("c07", "c08"), ("c03", "c08"), ("c03", "c07")):
        a = rd(f"L6v_chk1_{A}_{kind}_{tau}.parquet"); c = rd(f"L6v_chk1_{B}_{kind}_{tau}.parquet"); d = (c - a)
        dm, se = rw(d)
        line = f"{kind:4s} {B}-{A}: plain {d.mean()*100:+.2f}+-{d.std()/np.sqrt(len(d))*100:.2f} rw {dm*100:+.2f}+-{se*100:.2f} |"
        for g, m in groups.items():
            dd = d[m.values]; line += f" {g}({m.sum()}) {dd.mean()*100:+.2f}+-{dd.std()/np.sqrt(len(dd))*100:.2f} z{dd.mean()/(dd.std()/np.sqrt(len(dd))):+.1f};"
        print(line)
