"""L4 task 5 (heavy, CPU 8 procs): official per-well held-out scores of submission 15's fused pipeline under
(a) other thresholds tau and (b) other member weights, from the shared labelled table (best_val_table.parquet, member
scores p0..p4 = d10F, d11, d12, g31, e22; f = (2 p0 + p1 + p2 + p3 + p4) / 6). Same dump, same decoder (stage2.DEC).
Writes /workspace/scratch/diag/L4_stats/pw/<variant>.parquet (column s, index id)."""
import os, sys, time, json
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data
import stage2
S = "/workspace/scratch/diag/shared"; OUT = "/workspace/scratch/diag/L4_stats/pw"; os.makedirs(OUT, exist_ok=True)
pred = f"{S}/best_val"
d = pd.read_parquet(f"{S}/best_val_table.parquet", columns=["id", "ya", "k", "f", "p0", "p1", "p2", "p3", "p4"])
P = d[["p0", "p1", "p2", "p3", "p4"]].values
weights = {"w21111": [2, 1, 1, 1, 1], "w10000": [1, 0, 0, 0, 0], "w01000": [0, 1, 0, 0, 0], "w00100": [0, 0, 1, 0, 0],
           "w00010": [0, 0, 0, 1, 0], "w00001": [0, 0, 0, 0, 1], "w11111": [1, 1, 1, 1, 1], "w31111": [3, 1, 1, 1, 1],
           "w22111": [2, 2, 1, 1, 1], "w21211": [2, 1, 2, 1, 1], "w21121": [2, 1, 1, 2, 1], "w21112": [2, 1, 1, 1, 2],
           "w01111": [0, 1, 1, 1, 1], "w11000": [1, 1, 0, 0, 0], "w10011": [1, 0, 0, 1, 1]}
for k, w in weights.items():
    w = np.array(w, float); d[k] = (P * w).sum(1) / w.sum()
assert np.abs(d["w21111"] - d["f"]).max() < 1e-9
jobs = [("w21111", t) for t in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6)] + [(k, 0.35) for k in weights if k != "w21111"]
wells = data.wells_table(); mode = wells.set_index("id")["mode"]
sol = pd.read_csv("/workspace/rogii/data/train_curves_b12.csv", dtype={"id": str})
pool = get_context("fork").Pool(8)
t0 = time.time()
for col, tau in jobs:
    fn = f"{OUT}/{col}_t{tau:.2f}.parquet"
    if os.path.exists(fn):
        continue
    mean, pw = stage2.score_with(pred, d[["id", "ya", "k", col]], col, tau, sol, pool=pool)
    s = pd.Series(pw).dropna(); by = s.groupby(mode.loc[s.index]).mean()
    rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
    s.to_frame("s").to_parquet(fn)
    print(f"[{col} tau={tau}] DEC {json.dumps(stage2.DEC)} | mean {mean:.4f} | reweighted {rew:.4f} | " + " ".join(f"{k}:{by[k]:.3f}" for k in by.index) + f" | {time.time() - t0:.0f}s", flush=True)
pool.close(); pool.join()
print("DONE", flush=True)
