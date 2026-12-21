"""second pass of the keep / drop decision: inputs = first-pass score of the candidate, of the same curve in the other windows of the well (chain ch) and of its window / track; leave-one-batch-out on x09's four unseen batches.
 stack.py  -> log loss / AUC before and after, fx/s2big/stack.parquet"""
import sys, os, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd, xgboost as xgb
import stage2 as S
from lib import data
from sklearn.metrics import roc_auc_score, log_loss
X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; bad = set(open(f"{X}/misplaced.txt").read().split()); W = data.wells_table().set_index("id"); TM = data.test_table()["mode"].value_counts(normalize=True); lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
if __name__ == "__main__":
    t0 = time.time(); K = ["id", "ya", "k"]; D = pd.concat([S.load_table(f"{R}/x09/val"), S.load_table(f"{R}/x09/new")], ignore_index=True); p1 = pd.read_parquet(f"{X}/s2big/x_wells_sqrt_col_0.3.parquet").rename(columns={"s2": "p1"}); D = D.merge(p1, on=K, how="left"); print("rows", len(D), "without first-pass score", int(D.p1.isna().sum()), "| chain columns", [c for c in D.columns if c in ("ch", "tr", "trk", "track", "cl")], flush=True)
    D = D[D.p1.notna()].reset_index(drop=True); z = lg(D.p1.values); D["z"] = z; D["wy"] = D.ya // 1600
    def agg(keys, nm, cond=None):
        q = D if cond is None else D[cond]; g = q.groupby(keys).z; n = g.transform("size"); s = g.transform("sum"); D.loc[q.index, f"{nm}_n"] = n; D.loc[q.index, f"{nm}_mean"] = np.where(n > 1, (s - q.z) / np.maximum(n - 1, 1), np.nan); D.loc[q.index, f"{nm}_min"] = g.transform("min"); D.loc[q.index, f"{nm}_max"] = g.transform("max"); D.loc[q.index, f"{nm}_std"] = g.transform("std")
    agg(["id", "ch"], "ch", D.ch >= 0)
    D = D.sort_values(["id", "ch", "ya", "p1"]).reset_index(drop=True); same = (D.id == D.id.shift(1)) & (D.ch == D.ch.shift(1)) & (D.ch >= 0); D["z_up"] = np.where(same, D.z.shift(1), np.nan); D["d_up"] = np.where(same, D.ya - D.ya.shift(1), np.nan); sn = (D.id == D.id.shift(-1)) & (D.ch == D.ch.shift(-1)) & (D.ch >= 0); D["z_dn"] = np.where(sn, D.z.shift(-1), np.nan); D["d_dn"] = np.where(sn, D.ya.shift(-1) - D.ya, np.nan)
    D["e"] = D.p1; g = D.groupby(["id", "ya"]); D["win_sum"] = g.e.transform("sum"); D["win_rank"] = g.e.rank(ascending=False, method="first"); D["win_n50"] = (D.e > .5).groupby([D.id, D.ya]).transform("sum"); gw = D.groupby("id"); D["well_sum"] = gw.e.transform("sum") / gw.ya.transform("nunique"); D["doubt"] = np.minimum(D.e, 1 - D.e); D["well_doubt"] = D.groupby("id").doubt.transform("mean"); D["win_doubt"] = D.groupby(["id", "ya"]).doubt.transform("mean"); D["cnt_dev"] = D.win_sum - D.well_sum
    F2 = ["z", "ch_n", "ch_mean", "ch_min", "ch_max", "ch_std", "z_up", "d_up", "z_dn", "d_dn", "win_sum", "win_rank", "win_n50", "well_sum", "well_doubt", "win_doubt", "cnt_dev", "prob", "qual", "rows_frac", "row0", "row1", "max_other", "maxF_hi", "n_dup_hi", "trk_K", "trk_rank", "trk_width", "x_mean", "length", "mode_id", "zw_mean", "cl_med", "cl_topk"]; F2 = [f for f in F2 if f in D.columns]
    e = (D.counted & D.paired.notna() & ~D.id.isin(bad)).values; y = D.paired.fillna(0).astype(int).values; pt = D.id.map(W.part).values; md = D.id.map(W["mode"]).values; nc = D.id.map(D[e].groupby("id").size()).fillna(1).values; wt = 1 / nc; nm = pd.Series(md[e]).groupby(D.id.values[e]).first().value_counts(); wm = wt * np.array([TM.get(a, 0) / nm.get(a, 1) for a in md]); Z = D[F2].astype(np.float32).values; print("inputs", len(F2), f"{time.time() - t0:.0f}s", flush=True)
    def ev(nm_, p): f = lambda k, v: (round(float(log_loss(y[k], np.clip(p[k], 1e-4, 1 - 1e-4), sample_weight=v[k])), 4), round(float(roc_auc_score(y[k], p[k], sample_weight=v[k])), 4)); print(f"{nm_:34s} all {f(e, wt)} | test mix {f(e, wm)} | by batch {[f(e & (pt == b), wt) for b in ('b09', 'b10', 'b11', 'b12')]} | {time.time() - t0:.0f}s", flush=True)
    ev("first pass", D.p1.values); sw = wt ** .5
    for nm_, c, n in (("second pass, 15 leaves x 300", dict(max_leaves=15), 300), ("second pass, 7 leaves x 400", dict(max_leaves=7), 400)):
        p = np.zeros(len(D))
        for b in ("b09", "b10", "b11", "b12"):
            a = e & (pt != b); m = xgb.train({**dict(objective="binary:logistic", tree_method="hist", grow_policy="lossguide", max_depth=0, eta=0.04, subsample=0.8, colsample_bytree=0.5, min_child_weight=20.0, reg_lambda=10.0, seed=0, nthread=8), **c}, xgb.QuantileDMatrix(Z[a], y[a], weight=sw[a] / sw[a].mean(), nthread=8), num_boost_round=n); p[pt == b] = m.predict(xgb.DMatrix(Z[pt == b], nthread=8))
        ev(nm_, p); ev(nm_ + " + first, mean", 1 / (1 + np.exp(-(lg(p) + z[D.index.values] if False else (lg(p) + D.z.values) / 2))))
        D[K].assign(s2=p.astype(np.float32)).to_parquet(f"{X}/s2big/stack{c['max_leaves']}.parquet")
    imp = m.get_score(importance_type="total_gain"); s_ = sum(imp.values()); print("main inputs", {F2[int(k[1:])]: round(v / s_, 3) for k, v in sorted(imp.items(), key=lambda t: -t[1])[:10]})
