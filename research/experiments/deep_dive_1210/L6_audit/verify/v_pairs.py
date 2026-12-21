#!/usr/bin/env python
"""Verifier: extra paired reads on existing per-well official scores (dec/*.parquet): ConvNeXt-B vs S at matched
training budget, self-training lineage reads with the 1-bit group vs the ORIGINAL supervised parent, and d10 vs c03."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"
w = data.wells_table().set_index("id"); tr = w[w.part != "b12"]
fam = tr.groupby(["W", "mode"]).size()
b = w[w.part == "b12"].copy(); b["fam"] = [int(fam.get((r.W, r.mode), 0)) for r in b.itertuples()]
P = data.TEST_MODE_P
def rd(f): return pd.read_parquet(D + f).s.reindex(b.index)
def rw(d):
    mode = b["mode"]; n = mode.value_counts(); wt = np.array([P[m] / n[m] for m in mode]); wt /= wt.sum()
    dm = float((d * wt).sum()); se = float(np.sqrt((wt ** 2 * (d - dm) ** 2).sum())); return dm, se
def pair(fa, fb, lab):
    d = rd(fb) - rd(fa); dm, se = rw(d)
    s = f"{lab:40s} plain {d.mean()*100:+.2f}+-{d.std()/np.sqrt(len(d))*100:.2f} rw {dm*100:+.2f}+-{se*100:.2f} (z {dm/se:+.1f})"
    for g, m in (("unfam", b.fam < 20), ("pal", b["mode"] == "pal"), ("bw", b["mode"] == "bw")):
        dd = d[m.values]; s += f" | {g} {dd.mean()*100:+.2f}+-{dd.std()/np.sqrt(len(dd))*100:.2f}"
    print(s)
pair("single_c01_r3_0.35.parquet", "single_e01_0.35.parquet", "B@36k - S c01_r3@29.5k")
pair("single_c03_0.35.parquet", "single_e01_0.35.parquet", "B@36k - S c03_long@51.5k")
pair("single_c01_r3_0.35.parquet", "single_c02_st_0.35.parquet", "c02_st(8k ST) - c01_r3")
pair("single_c03_0.35.parquet", "single_c04_st_0.35.parquet", "c04_st(2.4k) - c03")
pair("single_c03_0.35.parquet", "single_c05_st_0.35.parquet", "c05_st(3k) - c03")
pair("single_c03_0.35.parquet", "d10_base_0.35.parquet", "d10 - c03 (supervised grandparent)")
pair("single_c04_st_0.35.parquet", "d10_base_0.35.parquet", "d10 - c04_st (parent)")
pair("single_c10_long_0.35.parquet", "single_c11_st_0.35.parquet", "c11_st - c10_long")
pair("single_c03_0.35.parquet", "single_c10_long_0.35.parquet", "c10_long - c03")
pair("single_c03_0.35.parquet", "single_g01_noaug_0.35.parquet", "g01_noaug - c03")
pair("single_c03_0.35.parquet", "single_c11_st_0.35.parquet", "c11_st - c03")
for f in ["single_c01_r3", "single_c02_st", "single_c03", "single_c04_st", "single_c05_st", "single_c10_long", "single_c11_st", "single_e01", "single_g01_noaug", "d10_base", "best15_f"]:
    s = rd(f + "_0.35.parquet"); mode = b["mode"]; n = mode.value_counts(); wt = np.array([P[m] / n[m] for m in mode]); wt /= wt.sum()
    print(f"{f:20s} n={s.notna().sum()} plain {s.mean():.4f} rw {float((s*wt).sum()):.4f}")
