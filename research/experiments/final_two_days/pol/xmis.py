"""why are unseen wells of the same tracing model worth more than a sibling's?   xmis.py <target> <variant>
 lobo      : target's own unseen wells of the two OTHER batches (no same-batch wells)
 sib       : as many wells (985) of the sibling;  sibq = the target's features mapped to the sibling's distribution (quantiles of both on b12, no labels)
 full/fullq: both siblings on b12 (0.5) + all unseen wells of the sibling + x03's;  fullq with the mapping"""
import sys, os, time; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools"); sys.path.insert(0, "/workspace/scratch/fx")
import numpy as np, pandas as pd
import pool as P
from lib import data
from sklearn.metrics import roc_auc_score, log_loss
m, v = sys.argv[1:3]; d = {"x06": "x09", "x09": "x06"}[m]; S = P.S; F = P.F; t0 = time.time(); X = "/workspace/scratch/fx"; R = "/workspace/rogii/work/runs/merged"; bad = set(open(f"{X}/misplaced.txt").read().split()); w = data.wells_table().set_index("id"); L = lambda a, b: S.load_table(f"{R}/{a}/{b}"); t = L(m, "new"); C = dict(lib="xgb", trees=800, kw=dict(eta=0.03))


def mapper(a, b, grid=2001):
    """per feature: value of model a -> value of model b at the same quantile (both measured on the same b12 wells); only features with many values"""
    M = {}; u = np.linspace(0, 1, grid)
    for f in F:
        x, y = a[f].values.astype(float), b[f].values.astype(float); x, y = x[np.isfinite(x)], y[np.isfinite(y)]
        if len(x) < 1000 or len(y) < 1000 or len(np.unique(x[:20000])) < 50 or len(np.unique(y[:20000])) < 50: continue
        M[f] = (np.quantile(x, u), np.quantile(y, u))
    def go(q):
        q = q.copy()
        for f, (qx, qy) in M.items(): s = q[f].values.astype(float); ok = np.isfinite(s); lo = np.searchsorted(qx, s[ok], "left"); hi = np.searchsorted(qx, s[ok], "right"); r = np.interp(s[ok], qx, np.arange(len(qx)), left=0, right=len(qx) - 1); tie = hi - lo > 1; r = np.where(tie, (lo + hi - 1) / 2, r); s[ok] = np.interp(r, np.arange(len(qy)), qy); q[f] = s.astype(np.float32)
        return q
    return go, M


if v == "lobo":
    z = np.full(len(t), np.nan); pt = t.id.map(w.part).values
    for b in sorted(set(pt)): te = pt == b; z[te] = P.score(P.fit(P.rows(t[~te], bad, 1., .5), C), t[te])
else:
    go = None
    if v.endswith("q"): go, M = mapper(L(m, "val"), L(d, "val")); t1 = go(t)
    else: t1 = t
    n = L(d, "new")
    if v.startswith("sib"): k = set(np.random.default_rng(0).permutation(sorted(set(n.id.unique()) - bad))[:985]); q = P.rows(n[n.id.isin(k)], bad, 1., .5)
    else: a = L(m, "val"); q = pd.concat([P.rows(go(a) if go else a, bad, .5, .5), P.rows(L(d, "val"), bad, .5, .5), P.rows(n, bad, 1., .5), P.rows(L("x03", "new"), bad, 1., .5)], ignore_index=True)
    z = P.score(P.fit(q, C), t1)
o = t[["id", "ya", "k", "counted", "paired"]].assign(s2=P.sg(z)); os.makedirs(f"{X}/pol/mis", exist_ok=True); o.to_parquet(f"{X}/pol/mis/{m}_{v}.parquet"); e = o[o.counted & o.paired.notna() & ~o.id.isin(bad)]; y = e.paired.astype(int).values; p = np.clip(e.s2.values, 1e-4, 1 - 1e-4); wt = (1 / e.id.map(e.groupby("id").size())).values; print(f"{m} {v:6s} | all {roc_auc_score(y, p, sample_weight=wt):.5f} / {log_loss(y, p, sample_weight=wt):.4f} | {time.time() - t0:.0f}s", flush=True)
