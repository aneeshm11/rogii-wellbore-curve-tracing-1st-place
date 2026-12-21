"""G1 step 2: out-of-fold probability that a stroke site lands within 4 px of an annotation (dots_b12.parquet, 415 held-out
wells). 5 folds by well (md5 hash), LightGBM trained on a subsample of the other folds, predicted on every site of the
held-out fold. Label-derived columns (d0, dmax) are excluded. Out: g1/dots_b12_oof.parquet (id, ya, k, row, p).
  LOG=... bash cpu.sh 8 dot_oof.py"""
import time, hashlib
import numpy as np, pandas as pd
import lightgbm as lgb

t0 = time.time()
d = pd.read_parquet("/workspace/scratch/g1/dots_b12.parquet")
FEATS = ["wd", "a", "dend", "dend_rel", "xm", "rowpos", "run", "dprev", "dnext", "iso", "n_sel", "n_rows", "xrange", "f", "ep_mean",
         "ep_min", "ep_max", "ep_n", "qual", "msc", "zfrac", "n_kept", "fam", "m_bw", "m_gray", "m_pal", "m_rgb", "m_rgba"]
ids = d.id.unique()
fold_of = {i: int(hashlib.md5(i.encode()).hexdigest()[:8], 16) % 5 for i in ids}
fold = d.id.map(fold_of).values
X = d[FEATS].astype(np.float32).values; y = d.hit.values
p = np.zeros(len(d), np.float32)
rng = np.random.default_rng(0)
params = dict(objective="binary", learning_rate=0.08, num_leaves=127, min_data_in_leaf=400, feature_fraction=0.9, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, num_threads=8, verbose=-1)
for k in range(5):
    tr = np.flatnonzero(fold != k); te = np.flatnonzero(fold == k)
    tr = rng.choice(tr, size=min(len(tr), 6_000_000), replace=False)
    m = lgb.train(params, lgb.Dataset(X[tr], y[tr]), num_boost_round=400)
    p[te] = m.predict(X[te], num_threads=8)
    from sklearn.metrics import roc_auc_score
    print(f"fold {k}: train {len(tr)} test {len(te)} | AUC {roc_auc_score(y[te], p[te]):.4f} | {time.time() - t0:.0f}s", flush=True)
    if k == 0:
        imp = pd.Series(m.feature_importance("gain"), FEATS).sort_values(ascending=False)
        print("   gain importance:", " ".join(f"{a}:{b / imp.sum():.2f}" for a, b in imp.head(10).items()), flush=True)
out = d[["id", "ya", "k", "row"]].copy(); out["p"] = p; out["hit"] = y
out.to_parquet("/workspace/scratch/g1/dots_b12_oof.parquet")
from sklearn.metrics import roc_auc_score
q = np.quantile(p, [0.5, 0.8, 0.9, 0.95])
print(f"OOF AUC {roc_auc_score(y, p):.4f} | hit rate overall {y.mean():.4f} | among p >= q50/q80/q90/q95: "
      + " ".join(f"{(y[p >= v]).mean():.4f}" for v in q) + f" | {time.time() - t0:.0f}s", flush=True)
