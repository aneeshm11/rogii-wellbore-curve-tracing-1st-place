"""per-well official scores of several score tables of one member (held-out wells), paired comparison.   s2cmp.py <member> <table:tau> ...   first = reference"""
import sys, os; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd
import stage2 as S
from multiprocessing import get_context
from lib import data
from sklearn.metrics import roc_auc_score, log_loss
if __name__ == "__main__":
    V = f"/workspace/rogii/work/runs/merged/{sys.argv[1]}/val"; bad = set(open("/workspace/scratch/fx/misplaced.txt").read().split()); sol = pd.read_csv("/workspace/rogii/data/train_curves_b12.csv", dtype={"id": str}); pool = get_context("fork").Pool(8); R = {}; mode = data.wells_table().set_index("id")["mode"]
    for a in sys.argv[2:]:
        t, tau = a.split(":"); d = pd.read_parquet(f"{V}/{t}.parquet"); _, pw = S.score_with(V, d, "s2", float(tau), sol, pool=pool); R[a] = pd.Series(pw).dropna(); e = d[d.counted & d.paired.notna() & ~d.id.isin(bad)]; w = 1 / e.id.map(e.groupby("id").size()); y = e.paired.astype(int); p = np.clip(e.s2, 1e-4, 1 - 1e-4); print(f"{a:28s} AUC {roc_auc_score(y, p, sample_weight=w):.4f} logloss {log_loss(y, p, sample_weight=w):.4f} (wells equal) score {R[a].mean():.4f}", flush=True)
    b = R[sys.argv[2]]
    for a in sys.argv[3:]:
        q = (R[a] - b) * 100; q = q[~q.index.isin(bad)]; s = q.sort_values(); by = q.groupby(mode.reindex(q.index)).mean().round(2).to_dict(); print(f"{a} against {sys.argv[2]}: {q.mean():+.3f} +- {q.std() / len(q) ** .5:.3f} | without the 3 worst and 3 best {s.iloc[3:-3].mean():+.3f} | better {int((q > .2).sum())} worse {int((q < -.2).sum())} | worst {s.head(4).round(1).to_dict()} best {s.tail(4).round(1).to_dict()} | {by}")
