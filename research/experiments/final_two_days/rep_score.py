"""official scores of chosen wells under several frames: plain decode with joins <= 256 px, no strokes.   rep_score.py <ids file> '<json {name: spec}>'   env: SOL_PATH, G1_PRED, G1_TABLE, G1_COL, G1_FIX_PRED, G1_FIX_TABLE, RF_*"""
import sys, json; IDS = open(sys.argv[1]).read().split(); SP = json.loads(sys.argv[2]); OUT = sys.argv[3]; sys.path.insert(0, "/workspace/scratch/fx"); sys.argv = ["x"]
import pandas as pd, numpy as np
from multiprocessing import get_context
import fastscore as FS
V = FS.V
def one(w): r = FS.one(w); return w, r[1]
if __name__ == "__main__":
    FS.prep(); ids = [i for i in IDS if i in V.KM and i in FS.SOL]; out = {}
    for nm, s in SP.items():
        V.SPEC = s
        with get_context("fork").Pool(9) as pool: out[nm] = dict(pool.map(one, ids, chunksize=1))
    d = pd.DataFrame(out); d.to_parquet(OUT); print(d.round(3).to_string()); print("mean", d.mean().round(4).to_dict(), len(d))
