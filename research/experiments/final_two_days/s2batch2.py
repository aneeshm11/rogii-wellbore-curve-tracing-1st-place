"""why does a keep/drop model fitted on x09's own unseen wells beat the one fitted on b12?   target: x09's candidates on the wells of one part; training sets of controlled size and origin.   s2batch.py <part> <variant>"""
import sys, os, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd, lightgbm as lgb
import stage2 as S
from multiprocessing import get_context
from lib import data
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, log_loss
if __name__ == "__main__":
    PART, VAR = sys.argv[1:3]; t0 = time.time(); R = "/workspace/rogii/work/runs/merged"; bad = set(open("/workspace/scratch/fx/misplaced.txt").read().split()); w = data.wells_table().set_index("id"); d = S.load_table(f"{R}/x09/new"); part = d.id.map(w.part); F = S.FEATS; ok = d.counted & d.paired.notna() & ~d.id.isin(bad); T = d[part == PART].copy(); O = d[(part != PART) & ok]; rng = np.random.default_rng(5); P = {**S.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}; T["s2"] = np.nan
    pick = lambda x, n: x[x.id.isin(rng.permutation(sorted(x.id.unique()))[:n])]
    if VAR == "same_part_cv":                                    # the other wells of the same part (5-fold, ~390 wells)
        ids = np.array(sorted(T.id.unique())); f = pd.Series(rng.permutation(len(ids)) % 5, index=ids)
        for k in range(5): q = T[ok.reindex(T.index) & (T.id.map(f) != k)]; m = lgb.LGBMClassifier(**P).fit(q[F], q.paired); b = T.id.map(f) == k; T.loc[b, "s2"] = m.predict_proba(T.loc[b, F])[:, 1]
        n = int(len(ids) * .8)
    else:
        B = S.load_table(f"{R}/s60s_i02/val"); B = B[B.counted & B.paired.notna() & ~B.id.isin(bad)]
        OWN = S.load_table(f"{R}/x09/val"); OWN = OWN[OWN.counted & OWN.paired.notna() & ~OWN.id.isin(bad)]
        q = {"b12_own": lambda: OWN, "all_plus_own": lambda: pd.concat([O, OWN], ignore_index=True), "b12_i02": lambda: B, "other_parts_390": lambda: pick(O, 390), "other_parts_all": lambda: O, "all_plus_b12": lambda: pd.concat([O, B], ignore_index=True)}[VAR](); n = q.id.nunique(); m = lgb.LGBMClassifier(**P).fit(q[F], q.paired); T["s2"] = m.predict_proba(T[F])[:, 1]
    e = T[T.counted & T.paired.notna() & ~T.id.isin(bad)]; y = e.paired.astype(int); p = np.clip(e.s2, 1e-4, 1 - 1e-4); wt = 1 / e.id.map(e.groupby("id").size()); print(f"{PART} {VAR:16s} training wells {n:5d} | AUC {roc_auc_score(y, p, sample_weight=wt):.4f} logloss {log_loss(y, p, sample_weight=wt):.4f} | {time.time() - t0:.0f}s fast", flush=True); sol = pd.read_csv(f"/workspace/rogii/data/train_curves_{PART}.csv", dtype={"id": str}); pool = get_context("fork").Pool(8); r = []
    for tau in (.35, .4, .45):
        mean, pw = S.score_with(f"{R}/x09/new", T, "s2", tau, sol, pool=pool); s = pd.Series(pw).dropna(); r.append((tau, round(float(s[~s.index.isin(bad)].mean()), 4)))
    print(f"{PART} {VAR:16s} training wells {n:5d} | AUC {roc_auc_score(y, p, sample_weight=wt):.4f} logloss {log_loss(y, p, sample_weight=wt):.4f} (wells equal) | score by threshold {r} | {time.time() - t0:.0f}s", flush=True)
