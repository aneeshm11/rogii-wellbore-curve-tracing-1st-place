"""CPU: official metric of a scored candidate table under a given decoder (env DEC_JSON).
  DEC_JSON='{"group":4}' bash cpu.sh 8 tools/dec_eval.py <pred_dir> <table.parquet> <col> <tau[,tau2..]> <tag>"""
import os, sys, json, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data
import stage2
pred, tab, col, taus, tag = sys.argv[1], sys.argv[2], sys.argv[3], [float(t) for t in sys.argv[4].split(",")], sys.argv[5]
t0 = time.time()
d = pd.read_parquet(tab, columns=["id", "ya", "k", col])
wells = data.wells_table(); mode = wells.set_index("id")["mode"]
parts = wells.set_index("id").loc[sorted(d.id.unique()), "part"].unique()
sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in parts])
pool = get_context("fork").Pool(8)
os.makedirs("/workspace/scratch/dec", exist_ok=True)
for tau in taus:
    mean, pw = stage2.score_with(pred, d, col, tau, sol, pool=pool)
    s = pd.Series(pw).dropna(); by = s.groupby(mode.loc[s.index]).mean()
    rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
    s.to_frame("s").to_parquet(f"/workspace/scratch/dec/{tag}_{tau}.parquet")
    print(f"[{tag} tau={tau}] DEC {json.dumps(stage2.DEC)} | mean {mean:.4f} | reweighted {rew:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index) + f" | {time.time() - t0:.0f}s", flush=True)
pool.close(); pool.join()
