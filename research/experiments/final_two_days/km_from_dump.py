"""score table (id, ya, k, f) of a rescored dump folder:  km_from_dump.py <dump dir> <out parquet>"""
import sys, os; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from multiprocessing import get_context
from lib import infer
D, O = sys.argv[1:3]


def one(f): return [(f[:-4], int(w["ya"]), k, float(p)) for w in infer.load_dump(f"{D}/{f}") for k, p in enumerate(w["prob"])]


if __name__ == "__main__":
    fs = sorted(f for f in os.listdir(D) if f.endswith(".npz") and ".part" not in f)
    with get_context("fork").Pool(8) as pool: r = pool.map(one, fs, chunksize=4)
    d = pd.DataFrame([x for a in r for x in a], columns=["id", "ya", "k", "f"]); d.to_parquet(O); print(len(fs), "wells", len(d), "candidates", int((d.f >= .35).sum()), "kept")
