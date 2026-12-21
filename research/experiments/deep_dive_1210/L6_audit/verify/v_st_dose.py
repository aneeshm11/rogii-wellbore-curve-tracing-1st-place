#!/usr/bin/env python
"""Verifier: self-training reads on ONE harness (production single pipelines runs/merged/s1Xs_*, own second stage,
re-scored by dec_eval with tags L6v_s1Xs_*). Parent/grandparent reads for every long (13-15k) run, short-vs-long
dose comparisons, and the e21/e22/g31 'better labels' / hard-well reads. Paired per well; plain and mode-reweighted."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"
w = data.wells_table().set_index("id"); tr = w[w.part != "b12"]
fam = tr.groupby(["W", "mode"]).size()
b = w[w.part == "b12"].copy(); b["fam"] = [int(fam.get((r.W, r.mode), 0)) for r in b.itertuples()]
P = data.TEST_MODE_P
def rd(t): return pd.read_parquet(D + f"L6v_{t}_0.35.parquet").s.reindex(b.index)
mode = b["mode"]; n = mode.value_counts(); WT = np.array([P[m] / n[m] for m in mode]); WT /= WT.sum()
def pair(A, B, lab):
    d = rd(B) - rd(A); dm = float((d * WT).sum()); se = float(np.sqrt((WT ** 2 * (d - dm) ** 2).sum()))
    s = f"{lab:52s} plain {d.mean()*100:+.2f}+-{d.std()/np.sqrt(len(d))*100:.2f} rw {dm*100:+.2f}+-{se*100:.2f} (z {dm/se:+.1f})"
    for g, m in (("unfam", b.fam < 20), ("pal", mode == "pal"), ("bw", mode == "bw")):
        dd = d[m.values]; s += f" | {g} {dd.mean()*100:+.2f}+-{dd.std()/np.sqrt(len(dd))*100:.2f}"
    print(s)
    return d
print("== short self-training (2.4k) on a supervised parent")
pair("s13s_c10", "s13s_c11", "c11_st(c10+2.4k, s11) - c10_long")
print("== long self-training runs vs parent")
pair("s13s_c04", "s13s_d10", "d10(c04+15k, s11) - c04_st")
pair("s13s_c11", "s15s_d11", "d11(c11+13k, s13) - c11_st")
pair("s13s_c05", "s17s_e21", "e21(c05+13k, s14 fused teacher) - c05_st")
pair("s13s_c05", "s19s_g31", "g31(c05+13k, s14_carve) - c05_st")
pair("s13s_d10", "s15s_d12", "d12(d10+13k, s13) - d10")
print("== long run vs the last supervised ancestor")
pair("s13s_c10", "s15s_d11", "d11 - c10_long (2.4k + 13k ST)")
print("== 'better labels' and hard wells")
pair("s13s_d10", "s17s_e21", "e21 - d10 (different parent)")
pair("s13s_d10", "s17s_e22", "e22 - d10 (different parent)")
pair("s17s_e21", "s19s_g31", "g31 - e21 (same parent/seed/steps; pseudo set differs)")
pair("s13s_c04", "s13s_c05", "c05_st - c04_st (parents of e21/g31 vs d10)")
