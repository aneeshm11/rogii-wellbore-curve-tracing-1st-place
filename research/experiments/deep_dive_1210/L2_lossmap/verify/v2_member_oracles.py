"""VERIFY L2-F2/F3 on the OFFICIAL metric path (stage2.score_with on the fused dump), instead of the 0.5/den approximation.
Columns (counted, labelled rows only are changed; others keep f):
  f        production fused score
  o_all    every decision right (paired -> 1, unpaired -> 0)
  o_any    'any member right' oracle: fix an error only if at least one member (p_j vs 0.35) decided right
  o_unan   fix ONLY the unanimous errors (no member right)
  o_conf   fix only confident errors (kept with f >= 0.8 or dropped with f <= 0.1)
  o_uc     fix only unanimous AND confident errors
  o_fp     fix only false keeps; o_fn  fix only false drops
Per-well official scores -> verify/v2_<col>.parquet; summary printed (plain / mode-rew / test mode x fam)."""
import os, sys, time
import numpy as np, pandas as pd
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data
import stage2
V = "/workspace/scratch/diag/L2_lossmap/verify"
PRED = "/workspace/scratch/diag/shared/best_val"
TAU = 0.35
t = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "ya", "k", "f", "p0", "p1", "p2", "p3", "p4", "counted", "paired"])
lab = t.counted.astype(bool) & t.paired.notna()
y = (t.paired == 1).values
kept = (t.f >= TAU).values
Pm = t[["p0", "p1", "p2", "p3", "p4"]].values >= TAU
n_right = np.where(y[:, None], Pm, ~Pm).sum(1)
err = lab.values & (kept != y)
unan = err & (n_right == 0)
conf = err & ((kept & (t.f.values >= 0.8)) | (~kept & (t.f.values <= 0.1)))
truth = np.where(y, 1.0, 0.0)
def fix(mask):
    return np.where(mask, truth, t.f.values)
t["o_all"] = fix(err); t["o_any"] = fix(err & (n_right > 0)); t["o_unan"] = fix(unan); t["o_conf"] = fix(conf); t["o_uc"] = fix(unan & conf)
t["o_fp"] = fix(err & kept); t["o_fn"] = fix(err & ~kept)
print(f"labelled {int(lab.sum())}, errors {int(err.sum())}, unanimous {int(unan.sum())}, confident {int(conf.sum())}, unan&conf {int((unan & conf).sum())}", flush=True)
cols = ["f", "o_all", "o_any", "o_unan", "o_conf", "o_uc", "o_fp", "o_fn"]
w = data.wells_table(); part = w.set_index("id")["part"]; mode = w.set_index("id")["mode"]
sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{p}.csv", dtype={"id": str}) for p in ["b12"]])
wt = pd.read_parquet(f"{V}/v1_wells.parquet").w
pool = get_context("fork").Pool(8)
res = {}
t0 = time.time()
for c in cols:
    mean, pw = stage2.score_with(PRED, t[["id", "ya", "k", c]], c, TAU, sol, pool=pool)
    s = pd.Series(pw).dropna(); s.to_frame("s").to_parquet(f"{V}/v2_{c}.parquet"); res[c] = s
    by = s.groupby(mode.loc[s.index]).mean()
    rew = sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index)
    tw = (wt.reindex(s.index) * s).sum()
    print(f"{c:7s} plain {s.mean():.5f} | mode-rew {rew:.5f} | test mode x fam {tw:.5f} | n {len(s)} | {time.time() - t0:.0f}s", flush=True)
pool.close(); pool.join()
base = res["f"]
out = {}
for c in cols[1:]:
    d = res[c] - base
    by = d.groupby(mode.loc[d.index]).mean()
    out[c] = dict(plain=d.mean() * 100, moderew=sum(data.TEST_MODE_P[k] * by[k] for k in by.index) / sum(data.TEST_MODE_P[k] for k in by.index) * 100,
                  test=(wt.reindex(d.index) * d).sum() * 100)
o = pd.DataFrame(out).T
o["share_of_o_all_test"] = o.test / o.loc["o_all", "test"]
print("\ngains over production f (pts)"); print(o.round(3).to_string())
