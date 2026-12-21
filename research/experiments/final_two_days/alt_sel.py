"""selector of alternative runs: out-of-fold (5 folds by well) regression of the true net effect per unit; prints the first-order value of rules; writes accepted runs.
  alt_sel.py <table dir> <out dir> [test table dir] [test out dir]"""
import sys, os, numpy as np, lightgbm as lgb
TD, OUT = sys.argv[1:3]; TT, TO = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else (None, None); os.makedirs(OUT, exist_ok=True)
src = open("/workspace/scratch/fx/alt_tab.py").read(); i0 = src.index("COLS = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); C = {c: i for i, c in enumerate(ns["COLS"])}
fs = sorted(f for f in os.listdir(TD) if f.endswith(".npz")); D = [np.load(f"{TD}/{f}") for f in fs]; X = np.concatenate([d["X"] for d in D]); M = np.concatenate([d["m"] for d in D]); W = np.concatenate([np.full(len(d["X"]), i) for i, d in enumerate(D)])
net = M[:, 5]; ok = np.isfinite(net); v = np.where(ok, net, 0.0); abs_ = X[:, C["cls"]] == 0; s = X[:, C["s_mean"]]
def show(nm, m): w = np.bincount(W[m], v[m], minlength=len(fs)); o = np.sort(w); print(f"  {nm:46s} runs {int(m.sum()):7d} | {v[m].sum():+.3f} pt | without the best well {v[m].sum() - o[-1]:+.3f} | wells better {int((w > 1e-5).sum())} worse {int((w < -1e-5).sum())}")
print(f"{len(X)} runs, {int(ok.sum())} on paired curves, first-order plain points at K 6.5")
show("rule in the file now: absent rows, 4+ models", abs_ & (s >= 4)); show("absent rows, any model", abs_); show("absent rows, 2+ models", abs_ & (s >= 2)); show("rows that differ, any model", ~abs_); show("rows that differ, 4+ models", ~abs_ & (s >= 4)); show("everything", np.ones(len(X), bool))
pull = ok & (M[:, 7] == -1); show("stretches that pull an idle curve into the zone", pull)
show("stretches that rescue a missed curve", ok & (M[:, 6] == -1))
# target per added point, weighted by the added length's worth; the sign decides
L = np.maximum(1.0, X[:, C["plen"]]); scale = np.abs(net); y = np.sign(net); wt = np.where(ok, np.abs(net), 0); wt = np.minimum(wt, np.quantile(wt[ok], 0.999)); wt = wt / wt[ok].mean(); fold = np.random.default_rng(11).permutation(len(fs)) % 5; F = fold[W]; tr0 = ok & (net != 0)
P = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.6, bagging_fraction=0.7, bagging_freq=1, lambda_l2=20.0, verbose=-1, num_threads=6, seed=3, deterministic=True, force_row_wise=True); p = np.zeros(len(X)); NR = 150
for f in range(5): tr = tr0 & (F != f); p[F == f] = lgb.train(P, lgb.Dataset(X[tr], (y[tr] > 0).astype(int), weight=wt[tr]), NR).predict(X[F == f])
for c in (0.3, 0.4, 0.5, 0.6): show(f"learned selector, p >= {c}", p >= c)
cut = float(os.environ.get("ACUT", 0.5))
for i, f in enumerate(fs):
    m = (W == i) & (p >= cut); np.save(f"{OUT}/{f[:-4]}.npy", M[m][:, :5].astype(np.int32))
full = lgb.train(P, lgb.Dataset(X[tr0], (y[tr0] > 0).astype(int), weight=wt[tr0]), NR); full.save_model(f"{OUT}/model.txt"); imp = full.feature_importance("gain"); o = np.argsort(-imp)[:10]; print("  main inputs:", {ns["COLS"][j]: round(float(imp[j] / imp.sum()), 3) for j in o})
if TT:
    os.makedirs(TO, exist_ok=True); n = k = 0
    for f in sorted(x for x in os.listdir(TT) if x.endswith(".npz")): d = np.load(f"{TT}/{f}"); q = full.predict(d["X"]); np.save(f"{TO}/{f[:-4]}.npy", d["m"][q >= cut][:, :5].astype(np.int32)); n += len(q); k += int((q >= cut).sum())
    print(f"  test: {k} of {n} runs accepted ({k / n:.3f}); held-out {(p >= cut).mean():.3f}")
