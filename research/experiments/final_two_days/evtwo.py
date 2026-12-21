"""one-pass against two-pass scores at the production members' b12 candidates (out of fold).   evtwo.py <pool with one pass> <pool with two passes>"""
import sys, pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score, log_loss
A, B = sys.argv[1:3]; X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; bad = set(open(f"{X}/misplaced.txt").read().split()); K = ["id", "ya", "k"]
for m in ("s28s_d10tr53f", "s52s_d10xr53f", "s27s_d11h", "s28s_d12t", "s28s_g31t", "s28s_e22t"):
    t = pd.read_parquet(f"{R}/{m}/val/cands.parquet", columns=K + ["counted", "paired"]); r = lambda p, n: pd.concat([pd.read_parquet(f"{X}/pools/{p}/{m}_{k}.parquet") for k in range(5)]).rename(columns={"q": n}); t = t.merge(r(A, "a"), on=K).merge(r(B, "one"), on=K).merge(pd.read_parquet(f"{X}/pools/{B}/{m}_val2.parquet").rename(columns={"q": "two"}), on=K); e = t[t.counted & t.paired.notna() & ~t.id.isin(bad)]; y = e.paired.astype(int); w = 1 / e.id.map(e.groupby("id").size()); print(f"{m:16s}", {n: (round(float(log_loss(y, np.clip(1 / (1 + np.exp(-e[n])), 1e-4, 1 - 1e-4), sample_weight=w)), 4), round(float(roc_auc_score(y, e[n], sample_weight=w)), 4)) for n in ("a", "one", "two")})
