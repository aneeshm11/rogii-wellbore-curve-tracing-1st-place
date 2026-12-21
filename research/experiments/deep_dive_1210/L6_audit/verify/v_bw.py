#!/usr/bin/env python
"""Verifier: per-mode means of every single pipeline and of submission 15 on b12 (1-bit wells in particular), and the
paired difference of submission 15 against the best supervised single on 1-bit wells."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"
w = data.wells_table().set_index("id"); b = w[w.part == "b12"]
mode = b["mode"]
tags = {"c03 (sup)": "single_c03_0.35", "c10 (sup)": "L6v_s13s_c10_0.35", "c04 (short ST)": "L6v_s13s_c04_0.35",
        "c05 (short ST)": "L6v_s13s_c05_0.35", "c11 (short ST)": "L6v_s13s_c11_0.35", "d10": "L6v_s13s_d10_0.35",
        "d11": "L6v_s15s_d11_0.35", "d12": "L6v_s15s_d12_0.35", "e21": "L6v_s17s_e21_0.35", "e22": "L6v_s17s_e22_0.35",
        "g31": "L6v_s19s_g31_0.35", "sub15 fusion": "best15_f_0.35"}
rows = []
S = {}
for k, t in tags.items():
    s = pd.read_parquet(D + t + ".parquet").s.reindex(b.index); S[k] = s
    rows.append(dict(pipe=k, **{m: round(s[mode == m].mean(), 4) for m in ["bw", "pal", "rgb", "rgba"]}))
print(pd.DataFrame(rows).to_string(index=False))
for ref in ("c10 (sup)", "c03 (sup)"):
    d = (S["sub15 fusion"] - S[ref])[mode == "bw"]
    print(f"sub15 - {ref} on 1-bit wells (31): {d.mean()*100:+.2f} +- {d.std()/np.sqrt(len(d))*100:.2f} pt; better {int((d>0.001).sum())} worse {int((d<-0.001).sum())}")
