import os, sys, time
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[k] = "6"
os.environ["MIN_PROB"] = "0"; os.environ["SUB_NDIGITS"] = "1"
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import guard
guard.limit_cpu(6)
X = "/workspace/scratch/fx"; LOGF = open(f"{X}/gbst_bench.log", "a", buffering=1)
def say(*a): print(*a, file=LOGF, flush=True)
try:
    import numpy as np, pandas as pd, xgboost as xgb
    import stage2 as S
    from lib import data
    from sklearn.metrics import roc_auc_score, log_loss
    t0 = time.time(); R = "/workspace/rogii/work/runs/merged"; bad = set(open(f"{X}/misplaced.txt").read().split()); F = list(S.FEATS); w = data.wells_table().set_index("id"); TM = data.test_table()["mode"].value_counts(normalize=True)
    D = pd.concat([S.load_table(f"{R}/x09/val"), S.load_table(f"{R}/x09/new")], ignore_index=True); D = D[D.counted & D.paired.notna() & ~D.id.isin(bad)].reset_index(drop=True); Z = D[F].astype(np.float32).values; y = D.paired.astype(int).values; pt = D.id.map(w.part).values; md = D.id.map(w["mode"]).values
    nc = D.id.map(D.groupby("id").size()).values; wt = 1 / nc; nm = pd.Series(md).groupby(D.id.values).first().value_counts(); wm = wt * np.array([TM.get(a, 0) / nm[a] for a in md]); say("loaded", round(time.time() - t0), Z.shape)
    B = dict(objective="binary:logistic", tree_method="hist", device="cuda", grow_policy="lossguide", max_leaves=31, max_depth=0, eta=0.03, subsample=0.8, colsample_bytree=0.7, min_child_weight=5.0, reg_lambda=5.0, max_bin=256, seed=0, nthread=6)
    C = [("base", {}, 800, .0), ("col 0.3", dict(colsample_bytree=0.3), 800, .0), ("wells sqrt", {}, 800, .5), ("wells sqrt, col 0.3", dict(colsample_bytree=0.3), 800, .5), ("wells sqrt, col 0.3, 1500", dict(colsample_bytree=0.3), 1500, .5), ("wells 0.75, col 0.3", dict(colsample_bytree=0.3), 800, .75), ("wells equal, col 0.3", dict(colsample_bytree=0.3), 800, 1.), ("wells sqrt, col 0.15, 1200", dict(colsample_bytree=0.15), 1200, .5), ("wells sqrt, col 0.3, mcw 20", dict(colsample_bytree=0.3, min_child_weight=20.), 800, .5), ("wells sqrt, col 0.3, 63 leaves", dict(colsample_bytree=0.3, max_leaves=63), 800, .5)]
    for nm_, c, n, ww in C:
        t1 = time.time(); p = np.zeros(len(D)); sw = wt ** ww; sw = sw / sw.mean()
        for b in ("b09", "b10", "b11", "b12"):
            a = pt != b; m = xgb.train({**B, **c}, xgb.QuantileDMatrix(Z[a], y[a], weight=sw[a], max_bin=256, nthread=6), num_boost_round=n); p[~a] = m.inplace_predict(Z[~a])
        p = np.clip(p, 1e-4, 1 - 1e-4); f = lambda k, v: (round(float(log_loss(y[k], p[k], sample_weight=v[k])), 4), round(float(roc_auc_score(y[k], p[k], sample_weight=v[k])), 4)); al = np.ones(len(D), bool); D[["id", "ya", "k"]].assign(s2=p.astype(np.float32)).to_parquet(f"{X}/s2big/x_{nm_.replace(' ', '_').replace(',', '')}.parquet")
        say(f"{nm_:32s} all {f(al, wt)} | test mix {f(al, wm)} | " + " ".join(f"{a} {f(md == a, wt)}" for a in ("bw", "pal", "rgb", "rgba")) + f" | {time.time() - t1:.0f}s")
    say("BENCH DONE")
except Exception:
    import traceback; say("FAILED", traceback.format_exc()[-1500:])
