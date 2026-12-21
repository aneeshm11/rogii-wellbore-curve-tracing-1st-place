"""Compares a re-run pipeline's tables with the original ones (tooling only).
  python cmp_tables.py <run_work_dir> <pipeline name> [...]
"""
import sys, os
import numpy as np, pandas as pd

ORIG = "/workspace/rogii/work/runs/merged"
work = sys.argv[1]
for pn in sys.argv[2:]:
    for side in ("val", "test"):
        for t in ("cands.parquet", "cands_s2.parquet", "cands_s2h.parquet"):
            a_p, b_p = f"{ORIG}/{pn}/{side}/{t}", f"{work}/runs/merged/{pn}/{side}/{t}"
            if not (os.path.exists(a_p) and os.path.exists(b_p)):
                continue
            a, b = pd.read_parquet(a_p), pd.read_parquet(b_p)
            if a.shape != b.shape or list(a.columns) != list(b.columns):
                print(f"{pn} {side} {t}: SHAPE/COLUMNS DIFFER {a.shape} vs {b.shape}")
                continue
            if a.equals(b):
                print(f"{pn} {side} {t}: identical {a.shape}")
                continue
            diffs = []
            for c in a.columns:
                if not a[c].equals(b[c]):
                    if np.issubdtype(a[c].dtype, np.number):
                        d = np.nanmax(np.abs(a[c].astype(float).values - b[c].astype(float).values))
                        diffs.append(f"{c}:{d:.2e}")
                    else:
                        diffs.append(f"{c}:non-numeric")
            print(f"{pn} {side} {t}: DIFFER in {len(diffs)} columns {diffs[:8]}")
