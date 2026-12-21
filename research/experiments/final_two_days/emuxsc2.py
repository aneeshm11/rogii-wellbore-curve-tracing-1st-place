"""official stroke-free scores of the replay (fx/emux/<member>.parquet) on the member's unseen batches.   emuxsc.py <member> <column>"""
import sys, os, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd
import stage2 as S
from multiprocessing import get_context
if __name__ == "__main__":
    m, c = sys.argv[1:3]; G = {"x06": ("b06", "b07", "b08"), "x09": ("b09", "b10", "b11")}; t0 = time.time(); X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; bad = set(open(f"{X}/misplaced.txt").read().split()); D = pd.read_parquet(f"{X}/emux/{m}.parquet"); sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{b}.csv", dtype={"id": str}) for b in G[m]], ignore_index=True); pool = get_context("fork").Pool(8); r = {}
    for t in (.3, .45, .5, .55): mean, pw = S.score_with(f"{R}/{m}/new", D, c, t, sol, pool=pool); r[f"t{int(round(t * 100))}"] = pd.Series(pw)
    d = pd.DataFrame(r); d = d[~d.index.isin(bad)]; d.to_parquet(f"{X}/emux/{m}_{c}_more.parquet"); print(f"{m} {c:6s} {d.mean().round(4).to_dict()} | {len(d)} wells | {time.time() - t0:.0f}s", flush=True)
