"""replay of the production situation on unseen batches: a member whose own keep/drop model M knows b12 only (as in production, with the misplaced wells), and a donor of the same recipe with ~1,500 further unseen wells.
 target = the member's candidates on the batches it never saw.   emu.py <member x06|x09> [step: fit | score <column>]"""
import sys, os, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import numpy as np, pandas as pd, lightgbm as lgb
import stage2 as S
from multiprocessing import get_context
from lib import data
from sklearn.metrics import roc_auc_score, log_loss
X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; F = list(S.FEATS); bad = set(open(f"{X}/misplaced.txt").read().split()); P = {**S.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}; G = {"x06": ("b06", "b07", "b08"), "x09": ("b09", "b10", "b11")}
use = lambda d, cl=True: d[d.counted & d.paired.notna() & (~d.id.isin(bad) if cl else True)]
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); sg = lambda z: 1 / (1 + np.exp(-z))
def fit(q, w=None, seeds=(0,), **kw): return [lgb.LGBMClassifier(**{**P, **kw, "random_state": s}).fit(q[F], q.paired.astype(int), sample_weight=w) for s in seeds]
pr = lambda ms, x: np.mean([lg(m.predict_proba(x[F])[:, 1]) for m in ms], 0)
if __name__ == "__main__":
    m, step = sys.argv[1], sys.argv[2]; d = {"x06": "x09", "x09": "x06"}[m]; OUT = f"{X}/emu"; os.makedirs(OUT, exist_ok=True); t0 = time.time()
    if step == "fit":
        vm, vd, nd, T = S.load_table(f"{R}/{m}/val"), S.load_table(f"{R}/{d}/val"), S.load_table(f"{R}/{d}/new"), S.load_table(f"{R}/{m}/new"); r = T[["id", "ya", "k", "counted", "paired"]].copy(); say = lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True); say("loaded")
        r["M"] = pr(fit(use(vm, False)), T); say("M"); r["Mc"] = pr(fit(use(vm)), T); say("M without misplaced wells"); q = pd.concat([use(vd), use(nd)], ignore_index=True); r["B"] = pr(fit(q), T); say("B"); r["B3"] = pr(fit(q, seeds=(1, 2), n_estimators=500, colsample_bytree=0.3), T); say("B3")
        q = pd.concat([use(vm), use(vd), use(nd)], ignore_index=True); w = np.ones(len(q)); w[:len(use(vm)) + len(use(vd))] = 0.5; r["J"] = pr(fit(q, w), T); say("pooled"); w[:len(use(vm))] = 1.0; w[len(use(vm)):len(use(vm)) + len(use(vd))] = 0.0; r["O"] = pr(fit(q[w > 0], w[w > 0]), T); say("own b12 + donor's new wells")
        r["MB50"] = .5 * r.M + .5 * r.B; r["MB75"] = .25 * r.M + .75 * r.B; r["MJ50"] = .5 * r.M + .5 * r.J; r["MB350"] = .5 * r.M + .5 * r.B3
        e = use(r); y = e.paired.astype(int); wt = 1 / e.id.map(e.groupby("id").size())
        for c in ("M", "Mc", "B", "B3", "J", "O", "MB50", "MB75", "MB350", "MJ50"): p = np.clip(sg(e[c]), 1e-4, 1 - 1e-4); print(f"{m} {c:6s} log loss {log_loss(y, p, sample_weight=wt):.4f} AUC {roc_auc_score(y, p, sample_weight=wt):.4f}", flush=True); r[c] = sg(r[c])
        r.to_parquet(f"{OUT}/{m}.parquet")
    else:
        c = sys.argv[3]; r = pd.read_parquet(f"{OUT}/{m}.parquet"); sol = pd.concat([pd.read_csv(f"/workspace/rogii/data/train_curves_{q}.csv", dtype={"id": str}) for q in G[m]], ignore_index=True); pool = get_context("fork").Pool(8); o = {}
        for t in (.35, .4, .45): mean, pw = S.score_with(f"{R}/{m}/new", r, c, t, sol, pool=pool); o[f"t{int(round(t * 100))}"] = pd.Series(pw)
        s = pd.DataFrame(o); s = s[~s.index.isin(bad)]; s.to_parquet(f"{OUT}/{m}_{c}.parquet"); print(f"{m} {c:6s} {s.mean().round(4).to_dict()} | {len(s)} wells | {time.time() - t0:.0f}s", flush=True)
