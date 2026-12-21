"""target: x09's candidates on b12.  Keep/drop models of the SAME tracing model with different training wells.   s2b12.py <variant>  -> fx/s2b12/<variant>.parquet (scores per candidate), <variant>_pw.parquet (official score per well)"""
import sys, os, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd, lightgbm as lgb
import stage2 as S
from multiprocessing import get_context
from sklearn.metrics import roc_auc_score, log_loss
if __name__ == "__main__":
    VAR = sys.argv[1]; t0 = time.time(); X = "/workspace/scratch/fx"; OUT = f"{X}/s2b12"; os.makedirs(OUT, exist_ok=True); R = "/workspace/rogii/work/runs/merged"; bad = set(open(f"{X}/misplaced.txt").read().split()); F = S.FEATS
    use = lambda d: d[d.counted & d.paired.notna() & ~d.id.isin(bad)]
    P = {**S.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}
    T = S.load_table(f"{R}/x09/val").copy(); N = use(S.load_table(f"{R}/x09/new")) if VAR != "own_cv" else None; seed = int(VAR.rsplit("_s", 1)[1]) if "_s" in VAR else 0; rng = np.random.default_rng(seed); base = VAR.rsplit("_s", 1)[0] if "_s" in VAR else VAR
    if base == "others_390": ids = rng.permutation(sorted(N.id.unique()))[:390]; N = N[N.id.isin(ids)]
    T["s2"] = 0.0; ids = np.array(sorted(T.id.unique())); f = pd.Series(np.random.default_rng(0).permutation(len(ids)) % 5, index=ids)
    if base in ("own_cv", "all_plus_own"):
        for k in range(5):
            q = use(T[T.id.map(f) != k]); q = q if N is None else pd.concat([N, q], ignore_index=True); m = lgb.LGBMClassifier(**P).fit(q[F], q.paired.astype(int)); b = T.id.map(f) == k; T.loc[b, "s2"] = m.predict_proba(T.loc[b, F])[:, 1]; n = q.id.nunique()
    else: m = lgb.LGBMClassifier(**P).fit(N[F], N.paired.astype(int)); T["s2"] = m.predict_proba(T[F])[:, 1]; n = N.id.nunique()
    T[["id", "ya", "k", "s2"]].to_parquet(f"{OUT}/{VAR}.parquet"); e = use(T); y = e.paired.astype(int); p = np.clip(e.s2, 1e-4, 1 - 1e-4); wt = 1 / e.id.map(e.groupby("id").size())
    print(f"b12 {VAR:14s} training wells {n:5d} | AUC {roc_auc_score(y, p, sample_weight=wt):.4f} logloss {log_loss(y, p, sample_weight=wt):.4f} (wells equal) | {time.time() - t0:.0f}s fast", flush=True)
    sol = pd.read_csv("/workspace/rogii/data/train_curves_b12.csv", dtype={"id": str}); pool = get_context("fork").Pool(8); r = {}
    for tau in (.35, .4):
        mean, pw = S.score_with(f"{R}/x09/val", T, "s2", tau, sol, pool=pool); r[f"t{int(tau * 100)}"] = pd.Series(pw)
    d = pd.DataFrame(r); d.to_parquet(f"{OUT}/{VAR}_pw.parquet"); print(f"b12 {VAR:14s} training wells {n:5d} | score {d.mean().round(4).to_dict()} (415 wells) | {time.time() - t0:.0f}s", flush=True)
