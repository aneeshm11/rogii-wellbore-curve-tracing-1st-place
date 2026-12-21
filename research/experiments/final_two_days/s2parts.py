"""keep/drop models of x09 (same tracing model everywhere, no mismatch): target batch scored with a model fitted on the wells of given other batches.   s2parts.py <target part> <training parts, comma-separated> <name>
-> fx/s2parts/<name>_<target>.parquet: official score per well at 0.35 and 0.40 (stroke-free), candidate metrics printed by scan type"""
import sys, os, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd, lightgbm as lgb
import stage2 as S
from multiprocessing import get_context
from lib import data
from sklearn.metrics import roc_auc_score, log_loss
if __name__ == "__main__":
    TP, TR, NAME = sys.argv[1], sys.argv[2].split(","), sys.argv[3]; t0 = time.time(); X = "/workspace/scratch/fx"; OUT = f"{X}/s2parts"; os.makedirs(OUT, exist_ok=True); R = "/workspace/rogii/work/runs/merged"; bad = set(open(f"{X}/misplaced.txt").read().split()); F = S.FEATS; w = data.wells_table().set_index("id")
    use = lambda d: d[d.counted & d.paired.notna() & ~d.id.isin(bad)]; new = S.load_table(f"{R}/x09/new"); part = new.id.map(w.part); val = S.load_table(f"{R}/x09/val"); get = lambda p: val if p == "b12" else new[part == p]
    P = {**S.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}; q = pd.concat([use(get(p)) for p in TR], ignore_index=True); m = lgb.LGBMClassifier(**P).fit(q[F], q.paired.astype(int)); T = get(TP).copy(); T["s2"] = m.predict_proba(T[F])[:, 1]; n = q.id.nunique(); T[["id", "ya", "k", "s2"]].to_parquet(f"{OUT}/{NAME}_{TP}_s2.parquet")
    e = use(T); e = e.assign(y=e.paired.astype(int), p=np.clip(e.s2, 1e-4, 1 - 1e-4), wt=1 / e.id.map(e.groupby("id").size()), md=e.id.map(w["mode"])); print(f"{TP} <- {','.join(TR)} ({n} wells) | logloss by type (wells equal):", {a: (int(g.id.nunique()), round(log_loss(g.y, g.p, sample_weight=g.wt), 4)) for a, g in e.groupby("md") if g.y.nunique() > 1}, "| all", round(log_loss(e.y, e.p, sample_weight=e.wt), 4), f"| {time.time() - t0:.0f}s", flush=True)
    sol = pd.read_csv(f"/workspace/rogii/data/train_curves_{TP}.csv", dtype={"id": str}); pool = get_context("fork").Pool(8); r = {}
    for tau in (.35, .4): mean, pw = S.score_with(f"{R}/x09/{'val' if TP == 'b12' else 'new'}", T, "s2", tau, sol, pool=pool); r[f"t{int(round(tau * 100))}"] = pd.Series(pw)
    d = pd.DataFrame(r); d = d[~d.index.isin(bad)]; d.to_parquet(f"{OUT}/{NAME}_{TP}.parquet"); print(f"{TP} <- {','.join(TR)} | score {d.mean().round(4).to_dict()} | by type {d.t35.groupby(d.index.map(w['mode'])).mean().round(4).to_dict()} | {time.time() - t0:.0f}s", flush=True)
