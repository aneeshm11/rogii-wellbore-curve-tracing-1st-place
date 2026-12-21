"""VERIFY L2-F3 on the OFFICIAL path: (a) global tau 0.30 / 0.40 vs 0.35; (b) count oracle: in each scored window keep the n_g
highest-f COUNTED candidates (n_g = true number of annotated curves), drop the other counted ones; uncounted rows keep f."""
import sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data
import stage2
V = "/workspace/scratch/diag/L2_lossmap"
PRED = "/workspace/scratch/diag/shared/best_val"
t = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "ya", "k", "f", "counted"])
win = pd.read_parquet(f"{V}/win_f.parquet", columns=["id", "ya", "n_g"])
t = t.merge(win, on=["id", "ya"], how="left")
cnt = t.counted.astype(bool) & t.n_g.notna()
t["rk"] = np.nan
t.loc[cnt, "rk"] = t[cnt].groupby(["id", "ya"]).f.rank(ascending=False, method="first")
t["topk"] = np.where(cnt, np.where(t.rk <= t.n_g, 1.0, 0.0), t.f)
print("counted rows in scored windows", int(cnt.sum()), "| kept by count oracle", int((t.topk[cnt] >= 0.35).sum()), "| kept by f", int((t.f[cnt] >= 0.35).sum()), flush=True)
w = data.wells_table(); mode = w.set_index("id")["mode"]
sol = pd.read_csv("/workspace/rogii/data/train_curves_b12.csv", dtype={"id": str})
wt = pd.read_parquet(f"{V}/verify/v1_wells.parquet").w
pool = get_context("fork").Pool(8); t0 = time.time(); res = {}
for col, tau in (("f", 0.30), ("f", 0.40), ("topk", 0.35)):
    mean, pw = stage2.score_with(PRED, t[["id", "ya", "k", col]], col, tau, sol, pool=pool)
    s = pd.Series(pw).dropna(); s.to_frame("s").to_parquet(f"{V}/verify/v9_{col}_{tau}.parquet")
    by = s.groupby(mode.loc[s.index]).mean(); rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
    base = pd.read_parquet(f"{V}/verify/v2_f.parquet").s.reindex(s.index)
    d = s - base; byd = d.groupby(mode.loc[d.index]).mean()
    print(f"{col}@{tau}: plain {s.mean():.5f} ({d.mean() * 100:+.2f}) | mode-rew {rew:.5f} | test {(wt.reindex(s.index) * s).sum():.5f} ({(wt.reindex(d.index) * d).sum() * 100:+.2f} pts)"
          f" | wells hurt {(d < -0.001).sum()} | {time.time() - t0:.0f}s", flush=True)
pool.close(); pool.join()
