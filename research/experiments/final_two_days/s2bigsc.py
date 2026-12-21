"""official stroke-free scores on b09-b11 of the saved leave-one-batch-out predictions (fx/s2big/<name>.parquet).   s2bigsc.py <name>"""
import sys, os, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd
import stage2 as S
from multiprocessing import get_context
if __name__ == "__main__":
    N = sys.argv[1]; t0 = time.time(); X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; bad = set(open(f"{X}/misplaced.txt").read().split()); D = pd.read_parquet(f"{X}/prodnew.parquet", columns=["id", "ya", "k", "large"]); q = pd.read_parquet(f"{X}/s2big/{N}.parquet"); D = D.merge(q, on=["id", "ya", "k"], how="left"); D["s2"] = D.s2.fillna(D.large)      # candidates without a label keep the score of the base model
    sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{b}.csv", dtype={"id": str}) for b in ("b09", "b10", "b11")], ignore_index=True); pool = get_context("fork").Pool(8); r = {}
    for t in (.35, .4): mean, pw = S.score_with(f"{R}/x09/new", D, "s2", t, sol, pool=pool); r[f"t{int(round(t * 100))}"] = pd.Series(pw)
    d = pd.DataFrame(r); d = d[~d.index.isin(bad)]; d.to_parquet(f"{X}/s2parts/big_{N}.parquet"); print(f"{N:34s} {d.mean().round(4).to_dict()} | {len(d)} wells | {time.time() - t0:.0f}s", flush=True)
