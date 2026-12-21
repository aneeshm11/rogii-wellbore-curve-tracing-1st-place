"""first-pass settings, leave-one-batch-out on x09's four unseen batches (XGBoost on the CPU, wells weighted by 1 / sqrt(candidates)).   lobo.py <name> '<xgb overrides>' <trees> <seeds>"""
import sys, os, time, json; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd, xgboost as xgb
import stage2 as S
from lib import data
from sklearn.metrics import roc_auc_score, log_loss
if __name__ == "__main__":
    N, O, NT, NS = sys.argv[1], json.loads(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); t0 = time.time(); X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; bad = set(open(f"{X}/misplaced.txt").read().split()); F = list(S.FEATS); w = data.wells_table().set_index("id"); TM = data.test_table()["mode"].value_counts(normalize=True)
    D = pd.concat([S.load_table(f"{R}/x09/val"), S.load_table(f"{R}/x09/new")], ignore_index=True); D = D[D.counted & D.paired.notna() & ~D.id.isin(bad)].reset_index(drop=True); Z = D[F].astype(np.float32).values; y = D.paired.astype(int).values; pt = D.id.map(w.part).values; md = D.id.map(w["mode"]).values; nc = D.id.map(D.groupby("id").size()).values; wt = 1 / nc; nm = pd.Series(md).groupby(D.id.values).first().value_counts(); wm = wt * np.array([TM.get(a, 0) / nm[a] for a in md]); sw = wt ** .5; z = np.zeros(len(D))
    P = {**dict(objective="binary:logistic", tree_method="hist", grow_policy="lossguide", max_leaves=31, max_depth=0, eta=0.03, subsample=0.8, colsample_bytree=0.3, min_child_weight=5.0, reg_lambda=5.0, max_bin=256, nthread=8), **O}
    for b in ("b09", "b10", "b11", "b12"):
        a = pt != b; q = xgb.QuantileDMatrix(Z[a], y[a], weight=sw[a] / sw[a].mean(), max_bin=256, nthread=8); T = xgb.DMatrix(Z[~a], nthread=8)
        for s in range(NS): z[~a] += xgb.train({**P, "seed": s}, q, num_boost_round=NT).predict(T, output_margin=True) / NS
    p = 1 / (1 + np.exp(-z)); f = lambda k, v: (round(float(log_loss(y[k], np.clip(p[k], 1e-4, 1 - 1e-4), sample_weight=v[k])), 4), round(float(roc_auc_score(y[k], p[k], sample_weight=v[k])), 5)); al = np.ones(len(D), bool); D[["id", "ya", "k"]].assign(s2=p.astype(np.float32)).to_parquet(f"{X}/s2big/l_{N}.parquet")
    print(f"{N:26s} all {f(al, wt)} | test mix {f(al, wm)} | " + " ".join(f"{a} {f(md == a, wt)}" for a in ("bw", "pal", "rgb", "rgba")) + f" | {time.time() - t0:.0f}s", flush=True)
