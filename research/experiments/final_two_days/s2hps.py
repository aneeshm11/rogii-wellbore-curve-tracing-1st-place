"""official stroke-free scores on b09-b11 (1,474 unseen wells) of the probabilities saved by s2hp.py.   s2hps.py <name> [<thresholds>]  -> fx/s2parts/hp_<name>.parquet"""
import sys, os, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd
import stage2 as S
from multiprocessing import get_context
if __name__ == "__main__":
    N = sys.argv[1]; TS = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0.35,0.4").split(",")]; t0 = time.time(); X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; bad = set(open(f"{X}/misplaced.txt").read().split())
    D = pd.read_parquet(f"{R}/x09/new/cands.parquet", columns=["id", "ya", "k", "counted", "paired"]); e = (D.counted & D.paired.notna() & ~D.id.isin(bad)).values; D["s2"] = 0.0; p = np.load(f"{X}/s2hp/{N}.npy"); assert e.sum() == len(p); D.loc[e, "s2"] = p
    sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{q}.csv", dtype={"id": str}) for q in ("b09", "b10", "b11")], ignore_index=True); pool = get_context("fork").Pool(8); r = {}
    for t in TS: mean, pw = S.score_with(f"{R}/x09/new", D, "s2", t, sol, pool=pool); r[f"t{int(round(t * 100))}"] = pd.Series(pw)
    d = pd.DataFrame(r); d = d[~d.index.isin(bad)]; d.to_parquet(f"{X}/s2parts/hp_{N}.parquet"); print(f"{N:34s} {d.mean().round(4).to_dict()} | {len(d)} wells | {time.time() - t0:.0f}s", flush=True)
