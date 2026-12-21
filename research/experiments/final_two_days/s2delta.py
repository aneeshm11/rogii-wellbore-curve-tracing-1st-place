"""transfer of further unseen wells to the production keep/drop models without a model mismatch.
 A = model of x09's b12 candidates only, B = model of x09's candidates on b12 + b09-b11 (same features, same tracing model): the difference logit B - logit A, taken at the PRODUCTION member's own
 candidates, is added to the member's own score.   s2delta.py val <fold 0-4>  | s2delta.py join   (b12, five folds by well; every model without the fold's wells)"""
import sys, os, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd, lightgbm as lgb
import stage2 as S
X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; OUT = f"{X}/s2delta"; F = S.FEATS; P = {**S.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}; SEEDS = (0, 1); bad = set(open(f"{X}/misplaced.txt").read().split())
MEM = {"d10t": ("s28s_d10tr53f", "cands_s2h.parquet"), "d10x": ("s52s_d10xr53f", "cands_s2h.parquet"), "d11h": ("s27s_d11h", "cands_s2.parquet"), "d12t": ("s28s_d12t", "cands_s2.parquet"), "g31t": ("s28s_g31t", "cands_s2.parquet"), "e22t": ("s28s_e22t", "cands_s2.parquet")}
use = lambda d, clean=True: d[d.counted & d.paired.notna() & (~d.id.isin(bad) if clean else True)]
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); sg = lambda z: 1 / (1 + np.exp(-z))
def fit(q, seed=0): return lgb.LGBMClassifier(**{**P, "random_state": seed}).fit(q[F], q.paired.astype(int))
def pr(ms, x): return np.mean([lg(m.predict_proba(x)[:, 1]) for m in ms], 0)
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); v9 = S.load_table(f"{R}/x09/val"); ids = np.array(sorted(v9.id.unique())); fold = pd.Series(np.random.default_rng(0).permutation(len(ids)) % 5, index=ids)
    if sys.argv[1] == "val":
        k = int(sys.argv[2]); n9 = use(S.load_table(f"{R}/x09/new"))[F + ["paired", "id"]]; o9 = use(v9[v9.id.map(fold) != k])[F + ["paired", "id"]]; A = [fit(o9, s) for s in SEEDS]; print("A", round(time.time() - t0), flush=True); q = pd.concat([n9, o9], ignore_index=True); B = [fit(q, s) for s in SEEDS]; print("B", round(time.time() - t0), flush=True)
        for m, (d_, tb) in {**MEM, "x09": ("x09", None)}.items():
            T = S.load_table(f"{R}/{d_}/val", *([tb] if tb else [])); f = T.id.map(fold); tr = use(T[f != k], clean=False); te = T[f == k]; x = te[F]; M = [fit(tr, 0)]; r = te[["id", "ya", "k", "counted", "paired"]].copy(); r["prod"] = te["s2"].values if tb else np.nan; r["m"] = pr(M, x); r["a"] = pr(A, x); r["b"] = pr(B, x); r.to_parquet(f"{OUT}/{m}_{k}.parquet"); print(m, k, round(time.time() - t0), flush=True)
    else:
        from sklearn.metrics import roc_auc_score, log_loss
        for m, (d_, tb) in {**MEM, "x09": ("x09", None)}.items():
            r = pd.concat([pd.read_parquet(f"{OUT}/{m}_{k}.parquet") for k in range(5)]); e = use(r); y = e.paired.astype(int); wt = 1 / e.id.map(e.groupby("id").size()); out = []
            for l in (0, .25, .5, .75, 1.0):
                for nm, base in (("m", r.m), ("p", lg(r["prod"]) if tb else r.m)): r[f"{nm}{int(100 * l)}"] = sg(base + l * (r.b - r.a))
                q = r.loc[e.index] if r.index.is_unique else None
            r = r.reset_index(drop=True); e = use(r); y = e.paired.astype(int); wt = 1 / e.id.map(e.groupby("id").size())
            for l in (0, 25, 50, 75, 100): out.append((l, *[round(float(log_loss(y, np.clip(e[c], 1e-4, 1 - 1e-4), sample_weight=wt)), 4) for c in (f"m{l}", f"p{l}")], *[round(float(roc_auc_score(y, e[c], sample_weight=wt)), 4) for c in (f"m{l}", f"p{l}")]))
            print(m, "strength, log loss (own folds, production folds), AUC (same):", out, "| B alone", round(float(log_loss(y, np.clip(sg(e.b), 1e-4, 1 - 1e-4), sample_weight=wt)), 4), flush=True); r.to_parquet(f"{OUT}/{m}.parquet")
            if tb: r[["id", "ya", "k"] + [f"{a}{l}" for a in "mp" for l in (0, 25, 50, 75, 100)]].to_parquet(f"{R}/{d_}/val/cands_s2d.parquet")
