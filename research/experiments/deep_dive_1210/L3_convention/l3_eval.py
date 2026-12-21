"""Official metric for several score columns of one table on one dump directory (copy of tools/dec_eval.py logic, one
pool for all columns). Writes per-well scores to /workspace/scratch/dec/L3_<tag>_<col>_0.35.parquet.
  SUB_NDIGITS=1 FAM_SET=all MIN_PROB=0 bash cpu.sh 8 l3_eval.py <dump_dir> <table.parquet> <col1,col2,...> <tag>"""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data
import stage2
pred, tab, cols, tag = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
tau = 0.35
t0 = time.time()
d = pd.read_parquet(tab, columns=["id", "ya", "k"] + cols)
wells = data.wells_table(); mode = wells.set_index("id")["mode"]
parts = wells.set_index("id").loc[sorted(d.id.unique()), "part"].unique()
sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
pool = get_context("fork").Pool(8)
for col in cols:
    dd = d[["id", "ya", "k", col]].copy(); dd[col] = dd[col].fillna(0.0)
    mean, pw = stage2.score_with(pred, dd, col, tau, sol, pool=pool)
    s = pd.Series(pw).dropna(); by = s.groupby(mode.loc[s.index]).mean()
    rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
    s.to_frame("s").to_parquet(f"/workspace/scratch/dec/L3_{tag}_{col}_{tau}.parquet")
    print(f"[L3_{tag}_{col} tau={tau}] mean {mean:.4f} | reweighted {rew:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index) + f" | {time.time() - t0:.0f}s", flush=True)
pool.close(); pool.join()
