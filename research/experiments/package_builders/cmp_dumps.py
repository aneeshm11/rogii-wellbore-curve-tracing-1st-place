"""Compares two dump folders array by array (tooling only).  python cmp_dumps.py <dir_a> <dir_b>"""
import sys, os
import numpy as np

a, b = sys.argv[1], sys.argv[2]
fa = sorted(f for f in os.listdir(a) if f.endswith(".npz") or f.endswith(".parquet"))
fb = sorted(f for f in os.listdir(b) if f.endswith(".npz") or f.endswith(".parquet"))
print("files", len(fa), len(fb), "same names" if fa == fb else "NAMES DIFFER")
diff = []
for f in fa:
    if f not in fb:
        continue
    if f.endswith(".parquet"):
        import pandas as pd
        if not pd.read_parquet(f"{a}/{f}").equals(pd.read_parquet(f"{b}/{f}")):
            diff.append(f)
        continue
    x, y = np.load(f"{a}/{f}", allow_pickle=True), np.load(f"{b}/{f}", allow_pickle=True)
    if sorted(x.files) != sorted(y.files):
        diff.append(f); continue
    for k in x.files:
        u, v = x[k], y[k]
        if u.shape != v.shape or u.dtype != v.dtype or not (np.array_equal(u, v, equal_nan=True) if u.dtype.kind in "fc" else np.array_equal(u, v)):
            diff.append(f"{f}:{k}"); break
print("differing:", len(diff), diff[:5])
