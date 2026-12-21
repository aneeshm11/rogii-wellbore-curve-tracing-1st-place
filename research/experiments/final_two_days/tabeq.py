"""are the candidate tables that the pooled model was trained on identical to those the package computes itself (run final_s92, bit-identical rebuild of s84)?"""
import pandas as pd, numpy as np, os, hashlib
W = "/workspace/rogii/work/runs/merged"; S = "/workspace/scratch/repro_run/final_s92/work/runs/merged"; bad = 0
for m in ("s20s_d10r53f", "s15s_d11", "s15s_d12", "s19s_g31", "s17s_e22", "s28s_d10tr53f", "s52s_d10xr53f", "s27s_d11h", "s28s_d12t", "s28s_g31t", "s28s_e22t"):
    for side in ("val", "test"):
        a, b = pd.read_parquet(f"{W}/{m}/{side}/cands.parquet"), pd.read_parquet(f"{S}/{m}/{side}/cands.parquet"); ok = a.shape == b.shape and list(a.columns) == list(b.columns); d = []
        if ok: d = [c for c in a.columns if not (a[c].equals(b[c]) or (a[c].dtype.kind == "f" and np.allclose(a[c], b[c], rtol=1e-6, atol=1e-7, equal_nan=True)))]
        t = "cands_s2h.parquet" if "r53f" in m else "cands_s2.parquet"; x, y = pd.read_parquet(f"{W}/{m}/{side}/{t}", columns=["id", "ya", "k", "s2"]), pd.read_parquet(f"{S}/{m}/{side}/{t}", columns=["id", "ya", "k", "s2"]); e = float(np.nanmax(np.abs(x.s2.values - y.s2.values))) if len(x) == len(y) else np.inf; bad += (not ok) or len(d) > 0 or e > 1e-6; print(f"{m:16s} {side:4s} {a.shape} same shape {ok} | columns that differ {d[:5]} | own scores max difference {e:.1e}")
a = pd.read_parquet(f"{W}/x09/new/cands.parquet"); p = f"{S}/x09/new/cands.parquet"; b = pd.read_parquet(p); c = [k for k in a.columns if k in b.columns and not (a[k].equals(b[k]) or (a[k].dtype.kind == "f" and np.allclose(a[k], b[k], rtol=1e-6, atol=1e-7, equal_nan=True)))]; print("x09 unseen wells", a.shape, b.shape, "| columns that differ", c[:6]); print("TABLES WITH DIFFERENCES:", bad + (len(c) > 0))
