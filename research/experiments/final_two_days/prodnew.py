"""the six production keep/drop models (fitted on the 415 b12 wells) as an average, at x09's candidates of b09-b11 (1,474 wells nobody has seen), against models fitted on other batches.   prodnew.py fit | score <column> """
import sys, os, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd, lightgbm as lgb
import stage2 as S
from multiprocessing import get_context
from lib import data
from sklearn.metrics import roc_auc_score, log_loss
X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; U = "/workspace/rogii/subs"; bad = set(open(f"{X}/misplaced.txt").read().split()); lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); sg = lambda z: 1 / (1 + np.exp(-z)); PN = ["s28s_d10t", "s52s_d10x", "s27s_d11h", "s28s_d12t", "s28s_g31t", "s28s_e22t"]
if __name__ == "__main__":
    t0 = time.time()
    if sys.argv[1] == "fit":
        T = S.load_table(f"{R}/x09/new"); r = T[["id", "ya", "k", "counted", "paired"]].copy(); P = []
        for p in PN: b = lgb.Booster(model_file=f"{U}/{p}/stage2.txt"); P.append(b.predict(T[b.feature_name()], num_threads=8)); print(p, b.num_trees(), f"{time.time() - t0:.0f}s", flush=True)
        r["six"] = np.mean(P, 0); r["d10t"] = P[0]; r["d11h"] = P[2]
        a = pd.concat([pd.read_parquet(f"{X}/s2parts/all_{b}_s2.parquet") for b in ("b09", "b10", "b11")]).rename(columns={"s2": "large"}); o = pd.concat([pd.read_parquet(f"{X}/s2parts/one_{b}_s2.parquet") for b in ("b09", "b10", "b11")]).rename(columns={"s2": "own12"}); r = r.merge(a, on=["id", "ya", "k"], how="left").merge(o, on=["id", "ya", "k"], how="left"); r["mix50"] = .5 * r.six + .5 * r.large; r["mix75"] = .25 * r.six + .75 * r.large
        e = r[r.counted & r.paired.notna() & ~r.id.isin(bad)]; y = e.paired.astype(int); wt = 1 / e.id.map(e.groupby("id").size())
        for c in ("d10t", "d11h", "six", "own12", "large", "mix50", "mix75"): p = np.clip(e[c], 1e-4, 1 - 1e-4); print(f"{c:6s} log loss {log_loss(y, p, sample_weight=wt):.4f} AUC {roc_auc_score(y, p, sample_weight=wt):.4f}", flush=True)
        r.to_parquet(f"{X}/prodnew.parquet")
    else:
        c = sys.argv[2]; r = pd.read_parquet(f"{X}/prodnew.parquet"); sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{q}.csv", dtype={"id": str}) for q in ("b09", "b10", "b11")], ignore_index=True); pool = get_context("fork").Pool(8); o = {}
        for t in (.35, .4): mean, pw = S.score_with(f"{R}/x09/new", r, c, t, sol, pool=pool); o[f"t{int(round(t * 100))}"] = pd.Series(pw)
        s = pd.DataFrame(o); s = s[~s.index.isin(bad)]; s.to_parquet(f"{X}/s2parts/pn_{c}.parquet"); print(f"{c:6s} {s.mean().round(4).to_dict()} | {len(s)} wells | {time.time() - t0:.0f}s", flush=True)
