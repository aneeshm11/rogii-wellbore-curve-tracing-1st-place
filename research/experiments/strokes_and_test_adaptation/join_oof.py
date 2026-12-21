"""G2 step 2: out-of-fold probability that a jump segment is a true join (joins_b12.parquet), 5 folds by well (md5)."""
import hashlib, time, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
t0 = time.time()
d = pd.read_parquet("/workspace/scratch/g1/joins_b12.parquet")
F = ["L", "Lrel", "e0", "e1", "xr", "before", "after", "plen", "ncross", "ypos", "f", "n_kept", "fam", "qual", "zfrac", "m_bw", "m_gray", "m_pal", "m_rgb", "m_rgba"]
fold = d.id.map(lambda i: int(hashlib.md5(i.encode()).hexdigest()[:8], 16) % 5).values
X = d[F].astype(np.float32).values; y = d.label.values.astype(int); p = np.zeros(len(d), np.float32)
prm = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, num_threads=8, verbose=-1)
for k in range(5):
    tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
    m = lgb.train(prm, lgb.Dataset(X[tr], y[tr]), num_boost_round=500)
    p[te] = m.predict(X[te])
    print(f"fold {k} AUC {roc_auc_score(y[te], p[te]):.4f}", flush=True)
    if k == 0:
        imp = pd.Series(m.feature_importance("gain"), F).sort_values(ascending=False); print("  importance:", " ".join(f"{a}:{b / imp.sum():.2f}" for a, b in imp.head(8).items()))
out = d[["id", "ya", "k", "part", "seg", "L"]].copy(); out["p"] = p; out["label"] = y
out.to_parquet("/workspace/scratch/g1/joins_b12_oof.parquet")
msg = f"OOF AUC {roc_auc_score(y, p):.4f}"
for lo_, hi_ in ((64, 256), (256, 512), (512, 1e9)):
    s = (out.L > lo_) & (out.L <= hi_)
    msg += f" | {lo_}-{int(min(hi_, 99999))}: AUC {roc_auc_score(y[s], p[s]):.3f}, true among p>=0.5 {y[s & (p >= 0.5)].mean():.3f} (n {int((s & (p >= 0.5)).sum())})"
print(msg + f" | {time.time() - t0:.0f}s", flush=True)
