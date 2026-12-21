"""VERIFY L8-3 (and a missed L8-6 variant), light job.
(1) Null rate of the analyst's out-of-support test (5th same-mode b12 neighbour beyond the 95th percentile of the b12
    leave-one-out distances) when the reference set has only 31 (bw) / 25 (pal) / 30 (rgba) wells: simulated with rgb b12 wells
    as reference AND as pseudo-test (same distribution, no shift).
(2) Within-cell b12-vs-test differences quoted by the analyst, with a FAMILY-CLUSTER bootstrap (test wells of one family
    are not independent) -> 95 % interval of the difference test - b12.
(3) Within-cell domain classifier b12 vs test on the confidence statistics only (no mode / familiarity / member-spread
    features), 5-fold CV AUC per mode, against a permutation null.
(4) Missed check for L8-6: does the 'distance of our kept count to the nearest COMMON annotated count of the family' add
    information about the per-well score beyond the analyst's predictor (correlation with the OOF residual)?"""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
A = "/workspace/scratch/diag/L8_testside"
pd.set_option("display.width", 220)
sv = pd.read_parquet(f"{A}/val_wells_pred.parquet"); st = pd.read_parquet(f"{A}/test_wells_pred.parquet")
for d in (sv, st):
    d["lcand"] = np.log1p(d.cand_pw); d["m"] = d["mode"].replace({"gray": "bw"})
    d["cell"] = d.m + "_" + np.where(d.fam < 20, "unf", "fam"); d["fk"] = d["mode"] + "_" + d.W.astype(int).astype(str)
F = ["exp_err_pw", "ek_pw", "ed_pw", "clean_share", "kf_mean", "fmax_mean", "kept_qual_L", "frag_k_sh", "lcand", "kstd_mean", "cnt_dev", "lfam", "unc_share", "kin_pw"]
sc = StandardScaler().fit(pd.concat([sv[F], st[F]]).fillna(0)); Xv = sc.transform(sv[F].fillna(0)); Xt = sc.transform(st[F].fillna(0))
rgb = np.flatnonzero(sv.m.values == "rgb"); rng = np.random.default_rng(0)
def d5(Xq, Xr, loo=False):
    D = np.sqrt(((Xq[:, None] - Xr[None]) ** 2).sum(-1))
    if loo:
        np.fill_diagonal(D, np.inf)
    return np.sort(D, 1)[:, 4]
print("(1) null exceedance rate of the analyst's out-of-support rule (rgb b12 wells as reference and as pseudo-test):")
for nref in (25, 30, 31):
    rates = []
    for b in range(500):
        ref = rng.choice(rgb, nref, replace=False); rest = np.setdiff1d(rgb, ref)
        thr = np.quantile(d5(Xv[ref], Xv[ref], loo=True), 0.95)
        rates.append((d5(Xv[rest], Xv[ref]) > thr).mean())
    rates = np.array(rates)
    print(f"   n_ref {nref}: mean {rates.mean():.3f} | median {np.median(rates):.3f} | 90th pct {np.quantile(rates, 0.9):.3f} | P(rate >= 0.133) {np.mean(rates >= 0.133):.2f} | P(rate >= 0.163) {np.mean(rates >= 0.163):.2f}")
# (2) family-cluster bootstrap of the within-cell differences
print("\n(2) test - b12 difference of cell means, family-cluster bootstrap 95 % interval (2,000 resamples):")
checks = [("bw_unf", "exp_err_pw"), ("bw_unf", "clean_share"), ("bw_unf", "cnt_dev"), ("pal_fam", "exp_err_pw"), ("pal_fam", "clean_share"),
          ("pal_fam", "unc_share"), ("pal_unf", "cnt_dev"), ("rgb_unf", "clean_share"), ("rgb_fam", "exp_err_pw"), ("bw_fam", "exp_err_pw")]
def cboot(d, col):
    g = d.groupby("fk")[col].agg(["sum", "size"]); keys = g.index.values
    out = []
    for b in range(2000):
        ix = rng.integers(0, len(keys), len(keys)); out.append(g["sum"].values[ix].sum() / g["size"].values[ix].sum())
    return np.array(out)
for cell, col in checks:
    a = sv[sv.cell == cell]; b = st[st.cell == cell]
    ba = cboot(a, col); bb = cboot(b, col); dif = bb - ba
    print(f"   {cell:8s} {col:12s}: b12 {a[col].mean():.3f} (n {len(a)}, {a.fk.nunique()} fam) | test {b[col].mean():.3f} (n {len(b)}, {b.fk.nunique()} fam) | "
          f"diff {b[col].mean() - a[col].mean():+.3f}, 95% [{np.quantile(dif, 0.025):+.3f}, {np.quantile(dif, 0.975):+.3f}] | top test family share {b.fk.value_counts(normalize=True).iloc[0]:.2f} ({b.fk.value_counts().index[0]})")
# (3) within-mode domain AUC on confidence statistics only
G = ["exp_err_pw", "ek_pw", "ed_pw", "clean_share", "kf_mean", "fmax_mean", "kept_qual_L", "frag_k_sh", "lcand", "cnt_dev", "unc_share", "kin_pw"]
print("\n(3) b12-vs-test domain classifier on confidence statistics only (no mode / familiarity / member spread), 5-fold CV AUC:")
for m in ("rgb", "bw", "pal"):
    for u in ("fam", "unf", "all"):
        a = sv[(sv.m == m) & ((sv.cell == f"{m}_{u}") | (u == "all"))]; b = st[(st.m == m) & ((st.cell == f"{m}_{u}") | (u == "all"))]
        X = pd.concat([a[G], b[G]]).fillna(0).values; y = np.r_[np.zeros(len(a)), np.ones(len(b))]
        def auc(yy):
            p = np.zeros(len(yy))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, yy):
                c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)); c.fit(X[tr], yy[tr]); p[te] = c.predict_proba(X[te])[:, 1]
            return roc_auc_score(yy, p)
        a0 = auc(y); null = [auc(rng.permutation(y)) for _ in range(40)]
        print(f"   {m:4s} {u:4s}: n b12 {len(a):3d} test {len(b):3d} | AUC {a0:.3f} | permutation null mean {np.mean(null):.3f}, 95th pct {np.quantile(null, 0.95):.3f}")
# (4) multimodal count distance vs OOF residual of the analyst's predictor
ann = pd.read_parquet(f"{A}/ann_pw_all.parquet"); atr = ann[ann.part != "b12"].dropna(subset=["ann_pw"])
famc = {k: g.ann_pw.round().astype(int).value_counts(normalize=True) for k, g in atr.groupby(["W", "mode"])}
def near(d):
    out = []
    for kin, W, mo in zip(d.kin_pw, d.W.astype(int), d["mode"]):
        vc = famc.get((W, mo))
        if vc is None or kin <= 0:
            out.append(np.nan); continue
        com = vc[vc >= 0.10].index.values
        out.append(np.min(np.abs(np.log(kin / np.maximum(com, 0.5)))) if len(com) else np.nan)
    return np.array(out)
sv["lr_near"] = near(sv); st["lr_near"] = near(st)
ntr = atr.groupby(["W", "mode"]).size()
sv["ntr"] = [ntr.get((int(W), mo), 0) for W, mo in zip(sv.W, sv["mode"])]; st["ntr"] = [ntr.get((int(W), mo), 0) for W, mo in zip(st.W, st["mode"])]
ok = sv.lr_near.notna() & (sv.ntr >= 3)
res = sv.s - sv.pred_oof
print(f"\n(4) b12 wells with a family of >= 3 training wells: {int(ok.sum())}; spearman(lr_near, s) {spearmanr(sv.lr_near[ok], sv.s[ok]).correlation:.3f}; "
      f"spearman(lr_near, OOF residual) {spearmanr(sv.lr_near[ok], res[ok]).correlation:.3f}; spearman(lr_near, pred_oof) {spearmanr(sv.lr_near[ok], sv.pred_oof[ok]).correlation:.3f}")
for lo, hi in ((0, 0.1), (0.1, 0.26), (0.26, 0.5), (0.5, 9)):
    m = ok & (sv.lr_near >= lo) & (sv.lr_near < hi); mt_ = (st.ntr >= 3) & (st.lr_near >= lo) & (st.lr_near < hi)
    print(f"   lr_near in [{lo}, {hi}): b12 {int(m.sum())} wells s {sv.s[m].mean():.3f} pred_oof {sv.pred_oof[m].mean():.3f} residual {res[m].mean():+.4f} (se {res[m].std() / np.sqrt(max(m.sum(), 1)):.4f}) "
          f"| test {int(mt_.sum())} wells, predicted {st.pred[mt_].mean():.3f}")
