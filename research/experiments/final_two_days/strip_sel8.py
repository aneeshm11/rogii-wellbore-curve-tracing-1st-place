"""selector of track-edge strips to leave out (out-of-fold by well).   strip_sel.py <val table> <out> [test table] [test out]"""
import sys, os, numpy as np, lightgbm as lgb
TD, OUT = sys.argv[1:3]; TT, TO = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else (None, None); os.makedirs(OUT, exist_ok=True); src = open("/workspace/scratch/fx/strip_tab5.py").read(); i0 = src.index("COLS = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); CUT = float(os.environ.get("SCUT", 0.5))
STD = os.environ.get("STDONLY") == "1"; C_ = [ns["COLS"].index(c) for c in ("range", "slen", "room")]
def load(f):                                                     # STDONLY: the strips of curves at least 104 px wide with at least 40 px of path in the strip
    d = np.load(f); X_, m_ = d["X"], d["m"]
    if STD: k = (X_[:, C_[0]] >= 104) & (X_[:, C_[1]] >= 40) & (X_[:, C_[2]] >= 30); X_, m_ = X_[k], m_[k]
    return {"X": X_, "m": m_}
fs = sorted(f for f in os.listdir(TD) if f.endswith(".npz")); D = [load(f"{TD}/{f}") for f in fs]; X = np.concatenate([d["X"] for d in D]); M = np.concatenate([d["m"] for d in D]);
BADW = set(open(os.environ["BADW"]).read().split()) if os.environ.get("BADW") else set()      # labelled wells whose annotation does not belong to the scan: no training on them
EXTRA = [d for d in os.environ.get("EXTRA", "").split(",") if d]; XE = np.zeros((0, X.shape[1] + 1), np.float32); VE = np.zeros(0)      # further labelled wells (other model, other parts): training only
for d_ in EXTRA:
    q = [load(f"{d_}/{f}") for f in sorted(os.listdir(d_)) if f.endswith(".npz") and f[:-4] not in BADW]; x_ = np.concatenate([t["X"] for t in q]); XE = np.concatenate([XE, np.column_stack([x_, np.ones(len(x_), np.float32)])]); VE = np.concatenate([VE, np.concatenate([t["m"][:, 4] for t in q])])
X = np.column_stack([X, np.zeros(len(X), np.float32)]); ns["COLS"] = ns["COLS"] + ["other"]; kE = np.isfinite(VE) & (VE != 0); XE, VE = XE[kE], VE[kE]; FE = float(os.environ.get("WEXTRA", 1)); ONLY = os.environ.get("ONLY_EXTRA") == "1"; print(f"extra training strips {len(VE)}, saved curves among them {int((VE > 0).sum())}")
W = np.concatenate([np.full(len(d["X"]), i) for i, d in enumerate(D)]); net = M[:, 4]; ok = np.isfinite(net); v = np.where(ok, net, 0)
NEG = float(os.environ.get("NEGW", 1.0)); v = np.where(v < 0, v * NEG, v); VE = np.where(VE < 0, VE * NEG, VE)                            # price of a wrong flag relative to leaving the strip out
def show(nm, m): w = np.bincount(W[m], v[m], minlength=len(fs)); o = np.sort(w); print(f"  {nm:34s} strips {int(m.sum()):6d} | {v[m].sum():+.3f} pt | without the 2 best wells {v[m].sum() - o[-2:].sum():+.3f} | wells better {int((w > 1e-4).sum())} worse {int((w < -1e-4).sum())}")
print(f"{len(X)} strips; saved curves {int((v > 1e-9).sum())}, worth {v[v > 0].sum():.3f} pt"); show("all strips", np.ones(len(X), bool)); show("strips under 3 % of the path", X[:, 0] < 0.03); y = (v > 0).astype(int); tr0 = ok & (v != 0) & ~np.isin(W, [j for j, f in enumerate(fs) if f[:-4] in BADW]); wt = np.abs(v); wt = np.minimum(wt, np.quantile(wt[tr0], .999)); cE = np.minimum(np.abs(VE), np.quantile(wt[tr0], .999)) * FE / wt[tr0].mean(); wt = wt / wt[tr0].mean(); yE = (VE > 0).astype(int)
J = lambda m_: (np.concatenate([X[m_], XE]), np.concatenate([y[m_], yE]), np.concatenate([wt[m_], cE])) if not ONLY else (XE, yE, cE)
DROP = [c for c in os.environ.get("DROPC", "").split(",") if c]; keep = [j for j, c in enumerate(ns["COLS"]) if c not in DROP]; X = X[:, keep]; XE = XE[:, keep]; ns["COLS"] = [ns["COLS"][j] for j in keep]; print(f"{len(keep)} inputs")
P = dict(objective="binary", learning_rate=0.03, num_leaves=8, min_data_in_leaf=100, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=30.0, verbose=-1, num_threads=4, seed=3, deterministic=True, force_row_wise=True); NR = 250; p = np.zeros(len(X))
for rep in range(3):
    F = (np.random.default_rng(20 + rep).permutation(len(fs)) % 5)[W]
    for f in range(5): tr = tr0 & (F != f); p[F == f] += lgb.train(dict(P, seed=3 + rep), (lambda t: lgb.Dataset(t[0], t[1], weight=t[2]))(J(tr)), NR).predict(X[F == f]) / 3
for c in (0.03, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5): show(f"selector, p >= {c}", p >= c)
full = [lgb.train(dict(P, seed=3 + rep), (lambda t: lgb.Dataset(t[0], t[1], weight=t[2]))(J(tr0)), NR) for rep in range(3)]; [b.save_model(f"{OUT}/model_{i}.txt") for i, b in enumerate(full)]; imp = sum(b.feature_importance("gain") for b in full); o = np.argsort(-imp)[:12]; print("  main inputs:", {ns["COLS"][j]: round(float(imp[j] / imp.sum()), 3) for j in o})
for c_ in (0.3, 0.5): q = np.bincount(W[p >= c_], v[p >= c_], minlength=len(fs)); print(f"  p >= {c_}: {q.sum():+.3f} +- {np.sqrt(((q - q.mean()) ** 2).sum()):.3f} pt; largest wells {[(fs[j][:-4], round(float(q[j]), 3)) for j in np.argsort(-np.abs(q))[:8]]}")
for i, f in enumerate(fs): q = W == i; np.save(f"{OUT}/{f[:-4]}.npy", np.column_stack([M[q][:, :4], p[q]]))
if TT:
    os.makedirs(TO, exist_ok=True); n = k = 0
    for f in sorted(x for x in os.listdir(TT) if x.endswith(".npz")): d = load(f"{TT}/{f}"); q = np.mean([b.predict(np.column_stack([d["X"], np.zeros(len(d["X"]), np.float32)])[:, keep]) for b in full], 0); np.save(f"{TO}/{f[:-4]}.npy", np.column_stack([d["m"][:, :4], q])); n += len(q); k += (q >= CUT).sum()
    print(f"  test: {k} of {n} strips left out ({k / n:.3f}); held-out {(p >= CUT).mean():.3f}")
