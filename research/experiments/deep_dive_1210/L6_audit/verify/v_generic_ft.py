#!/usr/bin/env python
"""Verifier: is c08_scbw's unfamiliar / narrow-scan gain specific to its 1-bit/gray rendering, or do all short
fine-tunes of c03_long show it? Paired against c03_long (12-07 harnesses: single_* and chk1_*), groups unfamiliar (<20
same-(W,mode) training wells), W<=1024, familiar."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"
w = data.wells_table().set_index("id"); tr = w[w.part != "b12"]
fam = tr.groupby(["W", "mode"]).size()
b = w[w.part == "b12"].copy(); b["fam"] = [int(fam.get((r.W, r.mode), 0)) for r in b.itertuples()]
def rd(t): return pd.read_parquet(D + t + ".parquet").s.reindex(b.index)
G = {"unfam": b.fam < 20, "W<=1024": b.W <= 1024, "familiar": b.fam >= 20}
for lab, A, B in [("g01_noaug (no flips/perm, 3k)", "single_c03_0.35", "single_g01_noaug_0.35"),
                  ("c04_st (ST 2.4k)", "single_c03_0.35", "single_c04_st_0.35"),
                  ("c05_st (ST 3k)", "single_c03_0.35", "single_c05_st_0.35"),
                  ("c10_long (+24k sup)", "single_c03_0.35", "single_c10_long_0.35"),
                  ("c07_sc (scale, 4k) [chk1]", "L6v_chk1_c03_s2_0.35", "L6v_chk1_c07_s2_0.35"),
                  ("c08_scbw (scale+bw/gray, 4k) [chk1]", "L6v_chk1_c03_s2_0.35", "L6v_chk1_c08_s2_0.35")]:
    d = rd(B) - rd(A); s = f"{lab:38s}"
    for g, m in G.items():
        dd = d[m.values]; s += f" | {g}({int(m.sum())}) {dd.mean()*100:+.2f}+-{dd.std()/np.sqrt(len(dd))*100:.2f}"
    print(s)
