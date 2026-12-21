"""selector of long joins: out-of-fold p(join is annotated) by well; first-order value of rules; p tables.   join_sel.py <val table> <out> [test table] [test out]"""
import sys, os, numpy as np, lightgbm as lgb
TD, OUT = sys.argv[1:3]; TT, TO = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else (None, None); os.makedirs(OUT, exist_ok=True); src = open("/workspace/scratch/fx/join_tab.py").read(); i0 = src.index("COLS = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns)
fs = sorted(f for f in os.listdir(TD) if f.endswith(".npz")); D = [np.load(f"{TD}/{f}") for f in fs]; X = np.concatenate([d["X"] for d in D]); M = np.concatenate([d["m"] for d in D]); W = np.concatenate([np.full(len(d["X"]), i) for i, d in enumerate(D)]); Lj, hit, net = M[:, 4], M[:, 5], M[:, 6]; ok = np.isfinite(net); v = np.where(ok, net, 0)
def show(nm, m): w = np.bincount(W[m], v[m], minlength=len(fs)); o = np.sort(w); print(f"  {nm:44s} joins {int(m.sum()):7d} | true {np.nanmean((hit[m & ok] >= 0.8)):.3f} | {v[m].sum():+.3f} pt | without the 2 best wells {v[m].sum() - o[-2:].sum():+.3f} | wells better {int((w > 1e-5).sum())} worse {int((w < -1e-5).sum())}")
for a, b in ((64, 256), (256, 512), (512, 1000), (1000, 1e9)): show(f"all joins {a}-{int(min(b, 9999))} px", (Lj > a) & (Lj <= b))
y = (hit >= 0.5).astype(int); wt = np.where(ok, np.abs(net), 0); wt = np.minimum(wt, np.quantile(wt[ok], 0.999)); wt = wt / wt[ok].mean() + 0.05; F = (np.random.default_rng(5).permutation(len(fs)) % 5)[W]
P = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=300, feature_fraction=0.6, bagging_fraction=0.7, bagging_freq=1, lambda_l2=20.0, verbose=-1, num_threads=9, seed=3, deterministic=True, force_row_wise=True); p = np.zeros(len(X)); NR = 200
for f in range(5): tr = ok & (F != f); p[F == f] = lgb.train(P, lgb.Dataset(X[tr], y[tr], weight=wt[tr]), NR).predict(X[F == f])
from sklearn.metrics import roc_auc_score; big = ok & (Lj > 256); print(f"  AUC all {roc_auc_score(y[ok], p[ok]):.3f} | longer than 256 px {roc_auc_score(y[big], p[big]):.3f}")
for c in (0.2, 0.35, 0.5, 0.65, 0.8): show(f"longer than 256 px and p >= {c}", (Lj > 256) & (p >= c))
for c in (0.05, 0.1, 0.2): show(f"64-256 px and p < {c} (would be cut)", (Lj <= 256) & (p < c))
for i, f in enumerate(fs): m = W == i; np.save(f"{OUT}/{f[:-4]}.npy", np.column_stack([M[m][:, :4], p[m]]))
full = lgb.train(P, lgb.Dataset(X[ok], y[ok], weight=wt[ok]), NR); full.save_model(f"{OUT}/model.txt"); imp = full.feature_importance("gain"); o = np.argsort(-imp)[:10]; print("  main inputs:", {ns["COLS"][j]: round(float(imp[j] / imp.sum()), 3) for j in o})
if TT:
    os.makedirs(TO, exist_ok=True); n = k = 0
    for f in sorted(x for x in os.listdir(TT) if x.endswith(".npz")): d = np.load(f"{TT}/{f}"); q = full.predict(d["X"]); np.save(f"{TO}/{f[:-4]}.npy", np.column_stack([d["m"][:, :4], q])); b = d["m"][:, 4] > 256; n += b.sum(); k += (q[b] >= 0.5).sum()
    print(f"  test: long joins accepted {k} of {n} ({k / max(1, n):.3f}); held-out {((p >= 0.5) & (Lj > 256)).sum() / (Lj > 256).sum():.3f}")
