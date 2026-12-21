"""selector of track-edge strips to leave out (out-of-fold by well).   strip_sel.py <val table> <out> [test table] [test out]"""
import sys, os, numpy as np, lightgbm as lgb
TD, OUT = sys.argv[1:3]; TT, TO = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else (None, None); os.makedirs(OUT, exist_ok=True); src = open("/workspace/scratch/fx/strip_tab.py").read(); i0 = src.index("COLS = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); CUT = float(os.environ.get("SCUT", 0.5))
N0 = ns["COLS"]; C = {c: i for i, c in enumerate(N0)}; GF = ["f", "z_home", "dz", "e", "slen", "f_bey", "dark", "n_bey", "z_bey", "msc", "n_same"]; COLS = N0 + ["g_n", "g_win", "g_perwin", "g_fmin", "g_fstd"] + ["g_" + c for c in GF]


def aug(X, m):
    """own features + the same quantities pooled over all strips of the well at the same track edge (side, cut within 20 px)"""
    if len(X) == 0: return np.zeros((0, len(COLS)), np.float32)
    o = np.lexsort((m[:, 3], m[:, 2])); new = np.r_[True, (np.diff(m[o, 2]) != 0) | (np.diff(m[o, 3]) > 20)]; g = np.empty(len(o), int); g[o] = np.cumsum(new) - 1; n = np.bincount(g); nw = max(1, len(np.unique(m[:, 0]))); mean = lambda c: np.bincount(g, X[:, c]) / n
    win = np.array([len(np.unique(m[g == q, 0])) for q in range(len(n))]); f = X[:, C["f"]]; fmin = np.full(len(n), 9.0); np.minimum.at(fmin, g, f); fm = mean(C["f"]); fs_ = np.sqrt(np.maximum(0, np.bincount(g, f * f) / n - fm ** 2))
    return np.column_stack([X, n[g], (win / nw)[g], (n / np.maximum(1, win))[g], fmin[g], fs_[g]] + [mean(C[c])[g] for c in GF]).astype(np.float32)


fs = sorted(f for f in os.listdir(TD) if f.endswith(".npz")); D = [np.load(f"{TD}/{f}") for f in fs]; X = np.concatenate([aug(d["X"], d["m"]) for d in D]); M = np.concatenate([d["m"] for d in D]); W = np.concatenate([np.full(len(d["X"]), i) for i, d in enumerate(D)]); net = M[:, 4]; ok = np.isfinite(net); v = np.where(ok, net, 0)
def show(nm, m): w = np.bincount(W[m], v[m], minlength=len(fs)); o = np.sort(w); print(f"  {nm:34s} strips {int(m.sum()):6d} | {v[m].sum():+.3f} pt | without the 2 best wells {v[m].sum() - o[-2:].sum():+.3f} | wells better {int((w > 1e-4).sum())} worse {int((w < -1e-4).sum())}")
print(f"{len(X)} strips; saved curves {int((v > 1e-9).sum())}, worth {v[v > 0].sum():.3f} pt"); show("all strips", np.ones(len(X), bool)); show("strips under 3 % of the path", X[:, 0] < 0.03); y = (v > 0).astype(int); tr0 = ok & (v != 0); wt = np.abs(v); wt = np.minimum(wt, np.quantile(wt[tr0], .999)); wt = wt / wt[tr0].mean()
P = dict(objective="binary", learning_rate=0.03, num_leaves=8, min_data_in_leaf=100, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=30.0, verbose=-1, num_threads=9, seed=3, deterministic=True, force_row_wise=True); NR = 250; p = np.zeros(len(X))
for rep in range(3):
    F = (np.random.default_rng(20 + rep).permutation(len(fs)) % 5)[W]
    for f in range(5): tr = tr0 & (F != f); p[F == f] += lgb.train(dict(P, seed=3 + rep), lgb.Dataset(X[tr], y[tr], weight=wt[tr]), NR).predict(X[F == f]) / 3
for c in (0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65): show(f"selector, p >= {c}", p >= c)
full = [lgb.train(dict(P, seed=3 + rep), lgb.Dataset(X[tr0], y[tr0], weight=wt[tr0]), NR) for rep in range(3)]; [b.save_model(f"{OUT}/model_{i}.txt") for i, b in enumerate(full)]; imp = sum(b.feature_importance("gain") for b in full); o = np.argsort(-imp)[:12]; print("  main inputs:", {COLS[j]: round(float(imp[j] / imp.sum()), 3) for j in o})
q = np.bincount(W[p >= 0.3], v[p >= 0.3], minlength=len(fs)); print(f"  p >= 0.3: {q.sum():+.3f} +- {np.sqrt(((q - q.mean()) ** 2).sum()):.3f} pt; largest wells {[(fs[j][:-4], round(q[j], 3)) for j in np.argsort(-np.abs(q))[:8]]}")
for i, f in enumerate(fs): q = W == i; np.save(f"{OUT}/{f[:-4]}.npy", np.column_stack([M[q][:, :4], p[q]]))
if TT:
    os.makedirs(TO, exist_ok=True); n = k = 0
    for f in sorted(x for x in os.listdir(TT) if x.endswith(".npz")): d = np.load(f"{TT}/{f}"); q = np.mean([b.predict(aug(d["X"], d["m"])) for b in full], 0); np.save(f"{TO}/{f[:-4]}.npy", np.column_stack([d["m"][:, :4], q])); n += len(q); k += (q >= CUT).sum()
    print(f"  test: {k} of {n} strips left out ({k / n:.3f}); held-out {(p >= CUT).mean():.3f}")
