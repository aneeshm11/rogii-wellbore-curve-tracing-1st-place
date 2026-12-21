"""value of the third sibling's wells (x03: 900 test-like wells of b01-b05) for the pooled keep / drop model, on batches the target member never saw.   emuc.py <target x06|x09> <without|with> [trees eta]
 without = as version B in the replay (both siblings on b12 + the other sibling's unseen wells), with = + x03's unseen wells; printed: log loss / AUC, wells equal, by type and for rare layouts; scores -> fx/emuc/<target>_<variant>.parquet"""
import sys, os, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools"); sys.path.insert(0, "/workspace/scratch/fx")
import numpy as np, pandas as pd
import pool as P
from lib import data
from sklearn.metrics import roc_auc_score, log_loss
if __name__ == "__main__":
    m, v = sys.argv[1:3]; NT = int(sys.argv[3]) if len(sys.argv) > 3 else 800; eta = float(sys.argv[4]) if len(sys.argv) > 4 else 0.03; d = {"x06": "x09", "x09": "x06"}[m]; S = P.S; t0 = time.time(); X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; os.makedirs(f"{X}/emuc", exist_ok=True); bad = set(open(f"{X}/misplaced.txt").read().split()); w = data.wells_table().set_index("id"); TM = data.test_table()["mode"].value_counts(normalize=True); al = w.groupby(["W", "mode"]).size()
    L = lambda a, b: S.load_table(f"{R}/{a}/{b}"); t = L(m, "new"); q = [P.rows(L(m, "val"), bad, .5, .5), P.rows(L(d, "val"), bad, .5, .5), P.rows(L(d, "new"), bad, 1., .5)]
    if v == "with": q.append(P.rows(L("x03", "new"), bad, 1., .5))
    q = pd.concat(q, ignore_index=True); z = P.score(P.fit(q, dict(lib="xgb", trees=NT, kw=dict(eta=eta))), t); o = t[["id", "ya", "k", "counted", "paired"]].assign(s2=P.sg(z)); o.to_parquet(f"{X}/emuc/{m}_{v}.parquet"); e = o[o.counted & o.paired.notna() & ~o.id.isin(bad)]; y = e.paired.astype(int).values; p = np.clip(e.s2.values, 1e-4, 1 - 1e-4); wt = (1 / e.id.map(e.groupby("id").size())).values; md = e.id.map(w["mode"]).values; fam = e.id.map({i: int(al[(w.W[i], w["mode"][i])]) - 1 for i in e.id.unique()}).values; nm = pd.Series(md).groupby(e.id.values).first().value_counts(); wm = wt * np.array([TM.get(a, 0) / nm[a] for a in md])
    f = lambda k, u: (round(float(log_loss(y[k], p[k], sample_weight=u[k])), 4), round(float(roc_auc_score(y[k], p[k], sample_weight=u[k])), 5)); a = np.ones(len(e), bool); print(f"{m} {v:8s} rows {len(q)} trees {NT} | all {f(a, wt)} | test mix {f(a, wm)} | " + " ".join(f"{b} {f(md == b, wt)}" for b in ("bw", "pal", "rgb", "rgba")) + f" | rare (<= 5) {f(fam <= 5, wt)} | {time.time() - t0:.0f}s", flush=True)
