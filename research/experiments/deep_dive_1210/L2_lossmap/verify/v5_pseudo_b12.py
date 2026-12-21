"""VERIFY L2-F10 premise: are b12 wells pseudo-labelled training wells of the fusion members (transductive like test)?
Replicates lib/train.py filter: pw.id in store & clean_frac >= pseudo_min_clean (default 0.5)."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
w = data.wells_table(); b12 = set(w[w.part == "b12"].id); te = set(data.test_table().id)
v = pd.read_parquet("/workspace/scratch/diag/L2_lossmap/verify/v1_wells.parquet")
R = "/workspace/rogii/work/runs"
rows = []
for m in ["d10_cst", "d11_cst", "d12_cst", "e22_cst", "g31_cst", "c04_st"]:
    cfg = json.load(open(f"{R}/{m}/cfg.json"))
    pw = pd.read_parquet(cfg["pseudo"] + "/wells.parquet"); mc = cfg.get("pseudo_min_clean", 0.5)
    pw = pw[pw.clean_frac >= mc]
    ib = set(pw.id) & b12; it = set(pw.id) & te
    vin = v.loc[sorted(ib)]; vout = v.drop(index=sorted(ib))
    rows.append(dict(model=m, pseudo=cfg["pseudo"].split("/")[-1], min_clean=mc, b12_in=len(ib), test_in=len(it),
                     s_b12_in=vin.s.mean(), s_b12_out=vout.s.mean(), unfam_in=int((vin.fam_n < 20).sum()), unfam_out=int((vout.fam_n < 20).sum())))
print(pd.DataFrame(rows).round(4).to_string(index=False))
