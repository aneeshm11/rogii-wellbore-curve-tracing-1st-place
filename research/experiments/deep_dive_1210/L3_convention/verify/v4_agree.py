"""VERIFY L3-F1 (kappa of matched chains) with my own kappa code on the analyst's saved matches, then probe the main
blind spot of the design - matching quality:
  (a) kappa by match-distance bin (does agreement rise steeply as the match gets tighter?)
  (b) "template twins": well pairs whose chain layouts match closely in BOTH directions; kappa inside twins vs others
  (c) mutual nearest neighbours (one-to-one) instead of one-directional NN
  (d) does the twin / mutual convention carry information beyond the model's fused score f (AUC inside f strata,
      logistic CV by well)?
  python v4_agree.py <table.parquet> <pm.parquet> <score_col> <tag>"""
import sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
sys.path.insert(0, "/workspace/scratch/diag/L3_convention")
import l3lib
tab, pmf, scol, tag = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
t0 = time.time()
t = pd.read_parquet(tab)
c = l3lib.chain_table(t, score_cols=[scol]); nw = t.groupby("id").nw_sc.first(); c["wt"] = c.nl / c.id.map(nw).clip(lower=1)
pm = pd.read_parquet(pmf)
y = c.y.values; wt = c.wt.values
print(f"{tag}: chains {len(c)} labelled {int((c.nl > 0).sum())} | match rows {len(pm)} | {time.time() - t0:.0f}s", flush=True)
assert np.isfinite(y[pm.ia.values]).all() and np.isfinite(y[pm.ib.values]).all()


def kap(ya, yb, w):
    w = w / w.sum(); po = float((w * (ya == yb)).sum()); p1 = float((w * ya).sum()); p2 = float((w * yb).sum())
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    return po, pe, (po - pe) / max(1e-9, 1 - pe)


def kline(m, lab):
    if len(m) < 30:
        print(f"  {lab:44s} n {len(m):7d} (too few)"); return
    po, pe, k = kap(y[m.ia.values], y[m.ib.values], wt[m.ia.values])
    po_u, pe_u, k_u = kap(y[m.ia.values], y[m.ib.values], np.ones(len(m)))
    print(f"  {lab:44s} n {len(m):7d} wells {m.A.nunique():4d} | agree {po:.3f} chance {pe:.3f} kappa {k:.3f} | unweighted kappa {k_u:.3f}", flush=True)


print("(1) re-derived kappa, S3all, all ordered pairs of families >= 3 wells")
for thr in (0.5, 1.0, 1.5, 3.0):
    kline(pm[pm.d <= thr], f"thr {thr}")
print("(a) by distance bin")
for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, 1e9)):
    kline(pm[(pm.d >= lo) & (pm.d < hi)], f"d in [{lo}, {hi})")
# (b) twins: per ordered pair, weighted share of A's chains matched within 0.5; twin = min over both directions >= q
cov = pm.assign(ok=(pm.d <= 0.5).astype(float) * wt[pm.ia.values], w=wt[pm.ia.values]).groupby(["A", "B"])[["ok", "w"]].sum()
cov = (cov.ok / cov.w).rename("cov")
cv = cov.reset_index(); rv = cv.rename(columns={"A": "B", "B": "A", "cov": "cov_r"})
cv = cv.merge(rv, on=["A", "B"], how="left"); cv["cmin"] = np.minimum(cv["cov"], cv.cov_r.fillna(0))
print(f"(b) ordered well pairs {len(cv)} | layout coverage (share of chains matched within 0.5, min of both directions): "
      f"median {cv.cmin.median():.3f}, q90 {cv.cmin.quantile(0.9):.3f}, pairs >= 0.5: {int((cv.cmin >= 0.5).sum())}, >= 0.7: {int((cv.cmin >= 0.7).sum())}")
pmc = pm.merge(cv[["A", "B", "cmin"]], on=["A", "B"], how="left")
for lo, hi in ((0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)):
    sel = pmc[(pmc.cmin >= lo) & (pmc.cmin < hi)]
    kline(sel[sel.d <= 1.0], f"pair coverage [{lo},{hi}) & d<=1.0")
    kline(sel[sel.d <= 0.5], f"pair coverage [{lo},{hi}) & d<=0.5")
# (c) mutual nearest neighbours
rev = pm[["A", "B", "ia", "ib"]].rename(columns={"A": "B", "B": "A", "ia": "ib", "ib": "ia"}).assign(mut=1)
pmm = pm.merge(rev, on=["A", "B", "ia", "ib"], how="left"); pmm["mut"] = pmm.mut.fillna(0).astype(bool)
print(f"(c) mutual NN share of match rows {pmm.mut.mean():.3f}")
for thr in (0.5, 1.0, 1.5, 3.0, 1e9):
    kline(pmm[pmm.mut & (pmm.d <= thr)], f"mutual NN, thr {thr}")
# (d) information beyond the model, for three reference definitions
pmm = pmm.merge(cv[["A", "B", "cmin"]], on=["A", "B"], how="left")
defs = {"S3all d<=1.0 (analyst-like)": pmm.d <= 1.0, "mutual & d<=1.0": pmm.mut & (pmm.d <= 1.0),
        "mutual & d<=0.5": pmm.mut & (pmm.d <= 0.5), "twins(cmin>=0.5) & mutual & d<=1.0": pmm.mut & (pmm.d <= 1.0) & (pmm.cmin >= 0.5)}
sm = c[scol + "_m"].values
for name, sel in defs.items():
    m = pmm[sel]
    g = m.assign(yb=y[m.ib.values]).groupby("ia").agg(conv=("yb", "mean"), nref=("yb", "size"))
    ia = g.index.values; ya = y[ia]; w_ = wt[ia]; s = sm[ia]; cv_ = g.conv.values
    if len(ia) < 100:
        print(f"(d) {name}: {len(ia)} targets (too few)"); continue
    auc_s = roc_auc_score(ya, s, sample_weight=w_); auc_c = roc_auc_score(ya, cv_, sample_weight=w_)
    # strata of the model's chain-mean score
    st = []
    for lo, hi in ((0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 0.98), (0.98, 1.01)):
        k = (s >= lo) & (s < hi)
        if k.sum() >= 40 and 0 < ya[k].mean() < 1:
            st.append(f"[{lo},{hi}) n{int(k.sum())} p{ya[k].mean():.2f} AUCconv {roc_auc_score(ya[k], cv_[k], sample_weight=w_[k]):.3f}")
    X = np.c_[np.log(np.clip(s, 1e-4, 1 - 1e-4) / (1 - np.clip(s, 1e-4, 1 - 1e-4))), cv_]
    o1 = np.zeros(len(ia)); o2 = np.zeros(len(ia)); grp = c.id.values[ia]
    for a, b in GroupKFold(5).split(X, ya, grp):
        o1[b] = LogisticRegression().fit(X[a, :1], ya[a], sample_weight=w_[a]).predict_proba(X[b, :1])[:, 1]
        o2[b] = LogisticRegression().fit(X[a], ya[a], sample_weight=w_[a]).predict_proba(X[b])[:, 1]
    coef = LogisticRegression().fit(X, ya, sample_weight=w_).coef_[0]
    wrong = (s >= 0.5) != (ya == 1)
    print(f"(d) {name}: targets {len(ia)} (w {w_.sum():.1f}) | wAUC model {auc_s:.4f} conv {auc_c:.4f} | logistic CV model {roc_auc_score(ya, o1, sample_weight=w_):.4f} -> +conv {roc_auc_score(ya, o2, sample_weight=w_):.4f} "
          f"(coef conv {coef[1]:+.2f}) | model-wrong chains {int(wrong.sum())}: majority conv = truth {np.average(((cv_[wrong] >= 0.5) == (ya[wrong] == 1)), weights=w_[wrong]) if wrong.any() else np.nan:.3f}", flush=True)
    print("      strata: " + " | ".join(st), flush=True)
print(f"done {time.time() - t0:.0f}s")
