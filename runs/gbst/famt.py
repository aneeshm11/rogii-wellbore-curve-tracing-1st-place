import sys, time, importlib.util, traceback, builtins
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import guard
guard.limit_cpu(6)
X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; LOG = open(f"{X}/famt.log", "a", buffering=1); t0 = time.time(); say = lambda *a: builtins.print(*a, f"| {time.time() - t0:.0f}s", file=LOG, flush=True)
try:
    import numpy as np, pandas as pd, xgboost as xgb
    from sklearn.metrics import roc_auc_score, log_loss
    import stage2 as S
    from lib import data
    bad = set(open(f"{X}/misplaced.txt").read().split()); F = list(S.FEATS); w = data.wells_table(); t = data.test_table(); TM = t["mode"].value_counts(normalize=True); W = w.set_index("id"); tr = w[w.part.isin([f"b{i:02d}" for i in range(1, 9)])]
    n1 = tr.groupby(["W", "mode"]).size(); n2 = tr.groupby("W").size(); Wt = np.sort(tr.W.values)
    D = pd.concat([S.load_table(f"{R}/x09/val"), S.load_table(f"{R}/x09/new")], ignore_index=True); D = D[D.counted & D.paired.notna() & ~D.id.isin(bad)].reset_index(drop=True); y = D.paired.astype(int).values; pt = D.id.map(W.part).values; md = D.id.map(W["mode"]).values
    u = pd.DataFrame({"id": D.id.unique()}); u["a"] = [np.log1p(n1.get((W.W[i], W["mode"][i]), 0)) for i in u.id]; u["b"] = [np.log1p(n2.get(W.W[i], 0)) for i in u.id]; u["c"] = [np.log1p(np.searchsorted(Wt, W.W[i] * 1.03) - np.searchsorted(Wt, W.W[i] * .97)) for i in u.id]; u["h"] = [np.log(W.H[i]) for i in u.id]; u = u.set_index("id")
    nc = D.id.map(D.groupby("id").size()).values; wt = 1 / nc; nm = pd.Series(md).groupby(D.id.values).first().value_counts(); wm = wt * np.array([TM.get(a, 0) / nm[a] for a in md]); fam = np.expm1(D.id.map(u.a).values); say("loaded", D.shape)
    P = dict(objective="binary:logistic", tree_method="hist", device="cuda", grow_policy="lossguide", max_leaves=31, max_depth=0, eta=0.03, subsample=0.8, colsample_bytree=0.3, min_child_weight=5.0, reg_lambda=5.0, max_bin=256, seed=0, nthread=6); sw = (1 / nc) ** .5; sw = sw / sw.mean(); Z0 = D[F].astype(np.float32).values
    for nm_, cols in (("with familiarity", ["a", "b", "c"]), ("familiarity + height", ["a", "b", "c", "h"]), ("seed 1 without", [])):
        Z = np.column_stack([Z0] + [D.id.map(u[c]).values.astype(np.float32) for c in cols]) if cols else Z0; p = np.zeros(len(D))
        for b in ("b09", "b10", "b11", "b12"):
            a = pt != b; m = xgb.train({**P, "seed": 1 if not cols else 0}, xgb.QuantileDMatrix(Z[a], y[a], weight=sw[a], max_bin=256, nthread=6), num_boost_round=800); p[~a] = m.predict(xgb.DMatrix(Z[~a], nthread=6))
        p = np.clip(p, 1e-4, 1 - 1e-4); f = lambda k, v: (round(float(log_loss(y[k], p[k], sample_weight=v[k])), 4), round(float(roc_auc_score(y[k], p[k], sample_weight=v[k])), 4)); al = np.ones(len(D), bool)
        say(f"{nm_:24s} all {f(al, wt)} | test mix {f(al, wm)} | " + " ".join(f"{a} {f(md == a, wt)}" for a in ("bw", "pal", "rgb", "rgba")) + f" | rare (<= 5) {f(fam <= 5, wt)} others {f(fam > 5, wt)}")
        D[["id", "ya", "k"]].assign(s2=p.astype(np.float32)).to_parquet(f"{X}/s2big/fam_{nm_.split()[0]}{len(cols)}.parquet")
    say("FAMT DONE")
except Exception: say("FAILED", traceback.format_exc()[-1500:])
guard.release_cores()
