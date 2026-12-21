"""Per candidate of a (merged) dump: does it belong to a predicted bundle region (>= 80 % of its rows inside a usable region)?
  bash cpu.sh 8 inside_flags.py <pred_dir> <out.parquet>"""
import os, sys, time, importlib.util
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import infer
PRED, OUT = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], PRED, "/dev/null", "0.25"]
spec = importlib.util.spec_from_file_location("rr", "/workspace/scratch/bundle/rib_regions.py"); rr = importlib.util.module_from_spec(spec); spec.loader.exec_module(rr)
def one(wid):
    out = []
    for w in infer.load_dump(f"{PRED}/{wid}.npz"):
        n = len(w["prob"])
        if n == 0: continue
        lo = w["lo"].astype(np.float32); hi = w["hi"].astype(np.float32); pp = lo >= 0; cen = 2 * (lo + hi + 1) / 2 - 0.5   # scan px of the interval centre
        ins = np.zeros(n, bool); reg = np.full(n, -1, np.int32); nreg = 0
        for j, r in enumerate(rr.regions_of(w)):
            if not r["ok"]: continue
            nreg += 1; b_in = pp & (cen >= r["x0"]) & (cen <= r["x1"]); nb = pp.sum(1); m = (nb >= 1) & (b_in.sum(1) >= 0.8 * nb); reg[m & ~ins] = j; ins |= m
        if nreg:
            out.append(pd.DataFrame(dict(id=wid, ya=int(w["ya"]), k=np.arange(n), inside=ins, reg=reg)))
    return pd.concat(out) if out else None
if __name__ == "__main__":
    ids = sorted(f[:-4] for f in os.listdir(PRED) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool:
        res = [r for r in pool.map(one, ids, chunksize=4) if r is not None]
    d = pd.concat(res).reset_index(drop=True); d.to_parquet(OUT)
    print(f"{len(ids)} wells | windows with regions {d.groupby(['id', 'ya']).ngroups} | candidates in those windows {len(d)} | inside a region {int(d.inside.sum())}")
