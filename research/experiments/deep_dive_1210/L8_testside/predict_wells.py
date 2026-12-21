"""L8: per-well score predictor from UNLABELLED statistics (wellstats_*.parquet), fitted on b12 (target = submission 15's
official per-well score), cross-validated with repeated 5-fold over wells; extrapolation checks (fit on familiar -> predict
unfamiliar; fit on rgb/rgba -> predict bw/pal); covariate-shift estimates of the TEST mean:
  (a) regression adjustment (mean of g(x) over test wells), (b) importance weighting by a b12-vs-test domain classifier,
  (c) doubly robust (a) + weighted residuals, plus the mode-reweighted b12 mean for reference.
Light job. python predict_wells.py -> pred_test.parquet, pred_val_oof.parquet"""
import sys, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, StratifiedKFold
from scipy.stats import spearmanr
import lightgbm as lgb
warnings.filterwarnings("ignore")
OUT = "/workspace/scratch/diag/L8_testside"
TEST_MODE_P = {"bw": 0.192, "gray": 0.004, "pal": 0.184, "rgb": 0.569, "rgba": 0.051}
sv = pd.read_parquet(f"{OUT}/wellstats_val.parquet"); st = pd.read_parquet(f"{OUT}/wellstats_test.parquet")
for d in (sv, st):
    for m in ("bw", "pal", "rgba"):
        d["m_" + m] = (d["mode"] == m).astype(float)
    d["m_scan"] = d["mode"].isin(["bw", "pal", "gray"]).astype(float)
    d["lcand"] = np.log1p(d.cand_pw); d["lkept"] = np.log1p(d.kept_pw); d["lnwin"] = np.log1p(d.n_win)
st.loc[st["mode"] == "gray", "m_bw"] = 1.0          # 4 gray test wells: closest mode = bw (b12 has no gray well)
F_SMALL = ["exp_err_pw", "ek_pw", "ed_pw", "clean_share", "kf_mean", "fmax_mean", "kept_qual_L", "frag_k_sh", "lcand", "kstd_mean",
           "cnt_dev", "lfam", "unf", "m_bw", "m_pal", "m_rgba"]
F_ALL = F_SMALL + ["unc_share", "pstd_mean", "flip_share", "mid_k_sh", "kflip_sh", "near_d_pk", "err_k_pk", "err_d_pk", "unc_share_L",
                   "kept_jit", "kept_wmean", "kept_zfrac", "zunc_k_sh", "iso_k_sh", "dup_k_sh", "col_k_sh", "trk_sur_abs", "cnt_off",
                   "nk_std", "lkept", "lnwin", "empty_share", "f_mean", "flip_pw", "unc_pw", "W"]
F_MODE = ["m_bw", "m_pal", "m_rgba"]
y = sv.s.values


def model(kind):
    if kind.startswith("ridge"):
        return make_pipeline(StandardScaler(), Ridge(alpha=float(kind.split("_")[1])))
    if kind == "lgb":
        return lgb.LGBMRegressor(n_estimators=300, learning_rate=0.02, num_leaves=4, min_child_samples=25, subsample=0.8,
                                 subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, verbose=-1, n_jobs=1)
    raise ValueError(kind)


def fitpred(kind, feats, tr, te_X):
    m = model(kind); X = sv.loc[tr, feats].fillna(0).values
    m.fit(X, y[sv.index.get_indexer(tr)]); return np.clip(m.predict(te_X), 0, 1)


def oof(kind, feats, reps=10):
    P = np.zeros((reps, len(sv)))
    for r in range(reps):
        for a, b in KFold(5, shuffle=True, random_state=r).split(sv):
            m = model(kind); m.fit(sv.iloc[a][feats].fillna(0).values, y[a])
            P[r, b] = np.clip(m.predict(sv.iloc[b][feats].fillna(0).values), 0, 1)
    return P.mean(0)


def rep(name, p):
    mse = np.mean((p - y) ** 2); base = np.mean((y - y.mean()) ** 2)
    by = pd.Series(p).groupby(sv["mode"].values).mean(); byy = pd.Series(y).groupby(sv["mode"].values).mean()
    unf = sv.unf.values == 1
    print(f"{name:28s} R2 {1 - mse / base:+.3f} | spearman {spearmanr(p, y).correlation:.3f} | MAE {np.mean(np.abs(p - y)):.4f} | "
          f"mean pred {p.mean():.4f} vs {y.mean():.4f} | unf pred {p[unf].mean():.4f} vs {y[unf].mean():.4f} | fam pred {p[~unf].mean():.4f} vs {y[~unf].mean():.4f} | "
          + " ".join(f"{k}:{by[k]:.3f}/{byy[k]:.3f}" for k in by.index), flush=True)


def rew(s, modes):
    by = pd.Series(s).groupby(np.asarray(modes)).mean()
    ks = [k for k in by.index if k in TEST_MODE_P]
    return sum(TEST_MODE_P[k] * by[k] for k in ks) / sum(TEST_MODE_P[k] for k in ks)


if __name__ == "__main__":
    print(f"b12 mean {y.mean():.4f} | reweighted (mode) {rew(y, sv['mode']):.4f}")
    res = {}
    for kind, feats, nm in [("ridge_1", F_MODE, "mode only (ridge)"), ("ridge_1", F_MODE + ["lfam", "unf"], "mode+fam (ridge)"),
                            ("ridge_10", F_SMALL, "small ridge a=10"), ("ridge_50", F_SMALL, "small ridge a=50"),
                            ("ridge_50", F_ALL, "all ridge a=50"), ("ridge_200", F_ALL, "all ridge a=200"),
                            ("lgb", F_SMALL, "small lgb"), ("lgb", F_ALL, "all lgb")]:
        p = oof(kind, feats); res[nm] = p; rep(nm, p)
    # extrapolation checks: fit on one part of b12, predict the other part (the test set is shifted towards both)
    print("\nextrapolation (fit on A, predict B): mean predicted vs actual on B")
    for nm, A in [("familiar -> unfamiliar", sv.unf == 0), ("rgb+rgba -> bw+pal", sv["mode"].isin(["rgb", "rgba"])),
                  ("unfamiliar -> familiar", sv.unf == 1), ("clean>=0.8 -> clean<0.8", sv.clean_share >= 0.8)]:
        tr = sv.index[A.values]; te = sv.index[~A.values]
        for kind, feats in [("ridge_50", [f for f in F_SMALL if not f.startswith("m_") and f != "unf"]), ("lgb", [f for f in F_SMALL if not f.startswith("m_") and f != "unf"]),
                            ("ridge_50", F_SMALL), ("ridge_50", F_ALL), ("lgb", F_ALL)]:
            p = fitpred(kind, feats, tr, sv.loc[te, feats].fillna(0).values); yt = sv.loc[te, "s"].values
            print(f"  {nm:26s} {kind:9s} {len(feats):2d} feats: n={len(te)} predicted {p.mean():.4f} actual {yt.mean():.4f} (A mean {sv.loc[tr, 's'].mean():.4f}) "
                  f"| spearman {spearmanr(p, yt).correlation:.3f}")
    # test predictions: fit on all b12; bootstrap the fit for an uncertainty of the TEST mean
    out = pd.DataFrame(index=st.index); out["mode"] = st["mode"]; out["W"] = st.W; out["fam"] = st.fam; out["unf"] = st.unf
    rng = np.random.default_rng(0)
    for kind, feats, nm in [("ridge_50", F_SMALL, "ridge_small"), ("ridge_200", F_ALL, "ridge_all"), ("lgb", F_SMALL, "lgb_small"), ("lgb", F_ALL, "lgb_all"),
                            ("ridge_1", F_MODE + ["lfam", "unf"], "modefam")]:
        Xt = st[feats].fillna(0).values
        out[nm] = fitpred(kind, feats, sv.index, Xt)
        bs = []
        for b in range(100 if kind.startswith("ridge") else 20):
            ix = rng.integers(0, len(sv), len(sv)); tr = sv.index[ix]
            m = model(kind); m.fit(sv.loc[tr, feats].fillna(0).values, sv.loc[tr, "s"].values); bs.append(np.clip(m.predict(Xt), 0, 1).mean())
        print(f"TEST {nm:12s}: predicted mean {out[nm].mean():.4f} (bootstrap of the b12 fit: sd {np.std(bs):.4f}) | by mode "
              + " ".join(f"{k}:{v:.3f}" for k, v in out.groupby('mode')[nm].mean().items()) + f" | unf {out[out.unf == 1][nm].mean():.4f} fam {out[out.unf == 0][nm].mean():.4f}", flush=True)
    # domain classifier b12 vs test on the same unlabelled statistics -> importance weights for b12 wells
    Xd = pd.concat([sv[F_ALL], st[F_ALL]]).fillna(0).values; yd = np.r_[np.zeros(len(sv)), np.ones(len(st))]
    pd_ = np.zeros(len(yd))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(Xd, yd):
        c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)); c.fit(Xd[a], yd[a]); pd_[b] = c.predict_proba(Xd[b])[:, 1]
    from sklearn.metrics import roc_auc_score
    print(f"\ndomain classifier b12 vs test (logistic, 5-fold): AUC {roc_auc_score(yd, pd_):.3f}")
    pv = np.clip(pd_[:len(sv)], 0.02, 0.98); wv = pv / (1 - pv) * len(sv) / len(st); wv = wv / wv.mean()
    ess = wv.sum() ** 2 / (wv ** 2).sum()
    print(f"importance-weighted b12 mean {np.average(y, weights=wv):.4f} (effective sample size {ess:.0f} of {len(sv)}) | plain {y.mean():.4f}")
    gv = res["small ridge a=50"]; dr = out["ridge_small"].mean() + np.average(y - gv, weights=wv)
    print(f"doubly robust (ridge_small + weighted OOF residual): {dr:.4f} | residual term {np.average(y - gv, weights=wv):+.4f}")
    c = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)); c.fit(Xd, yd)
    coef = pd.Series(c[-1].coef_[0], index=F_ALL).sort_values()
    print("domain classifier coefficients (standardised; + = more test-like):"); print(coef.round(3).to_string())
    oofd = pd.DataFrame(res, index=sv.index); oofd["s"] = y; oofd["w_imp"] = wv; oofd["mode"] = sv["mode"]; oofd["unf"] = sv.unf
    oofd.to_parquet(f"{OUT}/pred_val_oof.parquet"); out.to_parquet(f"{OUT}/pred_test.parquet")
