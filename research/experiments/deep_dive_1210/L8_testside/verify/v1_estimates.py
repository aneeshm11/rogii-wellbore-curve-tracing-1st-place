"""VERIFY L8-1: independent re-derivation of the full-test-mean estimates of submission 15.
(A) spot-check the analyst's per-well statistics against a recomputation from the shared tables;
(B) mode and mode x familiarity reweighting from scratch (own familiarity via stage2.fam_counts);
(C) per-well predictor: random KFold (analyst) vs GroupKFold by family (W, mode) -> OOF residual per cell, DR estimates;
(D) importance weighting (domain classifier) - reproduce 0.8625, bootstrap SE, which wells carry the weight, variants
    without the member-spread / confidence features;
(E) consistency of every estimator with the public board under a random 300-well public subset.
Light job: taskset -c 30-33 python v1_estimates.py"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
os.environ.setdefault("FAM_SET", "all")
from lib import data
import stage2
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, GroupKFold, StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

A = "/workspace/scratch/diag/L8_testside"; S = "/workspace/scratch/diag/shared"
P_ = {"bw": 0.192, "gray": 0.004, "pal": 0.184, "rgb": 0.569, "rgba": 0.051}
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
sv = pd.read_parquet(f"{A}/wellstats_val.parquet"); st = pd.read_parquet(f"{A}/wellstats_test.parquet")

# ---------------- (A) recompute a few statistics independently
def mystats(t, fcol):
    t = t.copy(); t["kept"] = (t[fcol] >= 0.35).astype(float); t["unc"] = ((t[fcol] >= 0.2) & (t[fcol] <= 0.6)).astype(float)
    t["ek"] = t.kept * (1 - t[fcol]); t["ed"] = (1 - t.kept) * t[fcol]
    w = t.groupby(["id", "ya"]).agg(nk=("kept", "sum"), nu=("unc", "sum"), ek=("ek", "sum"), ed=("ed", "sum"))
    w["clean"] = (w.nu == 0).astype(float); w["ee"] = w.ek + w.ed
    g = w.groupby("id").agg(kept_pw=("nk", "mean"), clean_share=("clean", "mean"), exp_err_pw=("ee", "mean"), n_win=("nk", "size"))
    g["kf_mean"] = t[t.kept > 0].groupby("id")[fcol].mean().reindex(g.index)
    return g
v = pd.read_parquet(f"{S}/best_val_table.parquet", columns=["id", "ya", "k", "f"])
t = pd.read_parquet(f"{S}/best_test_table.parquet", columns=["id", "ya", "k", "f", "f_raw"])
for nm, mine, theirs in (("b12", mystats(v, "f"), sv), ("test(f_raw)", mystats(t, "f_raw"), st)):
    d = {c: float(np.nanmax(np.abs(mine[c] - theirs[c].reindex(mine.index)))) for c in ["kept_pw", "clean_share", "exp_err_pw", "n_win", "kf_mean"]}
    print(f"(A) {nm}: max |mine - analyst| per column: " + " ".join(f"{k} {x:.2e}" for k, x in d.items()))
print(f"(A) fill rule on test: candidates with f >= 0.35 but f_raw < 0.35: {int(((t.f >= 0.35) & (t.f_raw < 0.35)).sum())}; with f != f_raw: {int((t.f != t.f_raw).sum())}")

# ---------------- (B) reweighting from scratch
wt = data.wells_table().set_index("id"); tt = data.test_table().set_index("id")
s = pd.read_parquet("/workspace/scratch/dec/best15_f_0.35.parquet").s
assert np.allclose(s.reindex(sv.index).values, sv.s.values)
fa_v, _ = stage2.fam_counts(list(sv.index)); fa_t, _ = stage2.fam_counts(list(tt.index))
V = pd.DataFrame({"s": s.reindex(sv.index), "mode": wt.loc[sv.index, "mode"], "fam": pd.Series(fa_v)}).loc[sv.index]
T = pd.DataFrame({"mode": tt["mode"], "fam": pd.Series(fa_t)})
print(f"(B) familiarity check: analyst fam == mine on b12 {bool((V.fam == sv.fam).all())}, on test {bool((T.fam.reindex(st.index) == st.fam).all())}")
bym = V.groupby("mode").s.mean(); rew = sum(P_[k] * bym[k] for k in bym.index) / sum(P_[k] for k in bym.index)
print(f"(B) b12 plain {V.s.mean():.4f} | mode-reweighted {rew:.4f} | test mode mix actual: " + str((T["mode"].value_counts(normalize=True)).round(3).to_dict()))
for d in (V, T):
    d["m"] = d["mode"].replace({"gray": "bw"}); d["u"] = np.where(d.fam < 20, "unf", "fam")
    d["fb"] = pd.cut(d.fam, [-1, 0, 4, 19, 99, 10 ** 9], labels=["0", "1-4", "5-19", "20-99", "100+"]).astype(str)
for cell in (["m"], ["m", "u"], ["m", "fb"]):
    cm = V.groupby(cell).s.mean(); cn = V.groupby(cell).size(); nt = T.groupby(cell).size()
    ok = [k for k in nt.index if k in cm.index]; est = (nt[ok] * cm[ok]).sum() / nt[ok].sum()
    # bootstrap within cells
    rng = np.random.default_rng(0); bs = []
    grp = V.groupby(cell).indices
    for b in range(2000):
        cmb = {k: V.s.values[rng.choice(ix, len(ix))].mean() for k, ix in grp.items()}
        bs.append(sum(nt[k] * cmb[k] for k in ok) / nt[ok].sum())
    print(f"(B) cells {'x'.join(cell):5s}: estimate {est:.4f} (bootstrap SE {np.std(bs):.4f}); smallest b12 cell {cn.min()} wells; test wells covered {nt[ok].sum()}")

# ---------------- (C) predictor: KFold vs GroupKFold by family
for d in (sv, st):
    for m in ("bw", "pal", "rgba"):
        d["m_" + m] = (d["mode"] == m).astype(float)
    d["lcand"] = np.log1p(d.cand_pw)
st.loc[st["mode"] == "gray", "m_bw"] = 1.0
F_SMALL = ["exp_err_pw", "ek_pw", "ed_pw", "clean_share", "kf_mean", "fmax_mean", "kept_qual_L", "frag_k_sh", "lcand", "kstd_mean",
           "cnt_dev", "lfam", "unf", "m_bw", "m_pal", "m_rgba"]
y = sv.s.values; fam_key = (sv["mode"] + "_" + sv.W.astype(int).astype(str)).values
def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=50.0))
def oof(feats, splitter, reps=10):
    P = np.zeros((reps, len(sv))); X = sv[feats].fillna(0).values
    for r in range(reps):
        if splitter == "kfold":
            it = KFold(5, shuffle=True, random_state=r).split(X)
        else:   # GroupKFold by family with a random permutation of the family labels per repetition
            u = np.unique(fam_key); perm = dict(zip(u, np.random.default_rng(r).permutation(len(u))))
            it = GroupKFold(5).split(X, groups=np.array([perm[k] for k in fam_key]))
        for a, b in it:
            m = ridge(); m.fit(X[a], y[a]); P[r, b] = np.clip(m.predict(X[b]), 0, 1)
    return P.mean(0)
m = ridge(); m.fit(sv[F_SMALL].fillna(0).values, y); pt = np.clip(m.predict(st[F_SMALL].fillna(0).values), 0, 1)
cellv = sv["mode"].replace({"gray": "bw"}) + "_" + np.where(sv.fam < 20, "unf", "fam")
cellt = st["mode"].replace({"gray": "bw"}) + "_" + np.where(st.fam < 20, "unf", "fam")
print(f"(C) ridge_small fitted on all b12 -> TEST mean {pt.mean():.4f}")
res_tab = {}
for sp in ("kfold", "groupfam"):
    p = oof(F_SMALL, sp); r2 = 1 - np.mean((p - y) ** 2) / np.var(y); res = y - p
    rr = pd.Series(res, index=sv.index).groupby(cellv.values).agg(["size", "mean", "std"]); rr["se"] = rr["std"] / np.sqrt(rr["size"])
    res_tab[sp] = rr
    # stratified DR (no shrink, and shrink k=10)
    for k in (0.0, 10.0):
        g = res.mean(); tot = 0.0
        for c, ix in pd.Series(np.arange(len(st)), index=st.index).groupby(cellt.values):
            vb = res[cellv.values == c]; r_ = (vb.sum() + k * g) / (len(vb) + k)
            tot += len(ix) * (pt[ix.values].mean() + r_)
        print(f"(C) {sp:8s} OOF R2 {r2:+.3f} spearman {spearmanr(p, y).correlation:.3f} | stratified DR (shrink {k:.0f}) TEST mean {tot / len(st):.4f}")
print("(C) OOF residual (actual - predicted) by mode x familiarity, KFold vs GroupKFold(family):")
print(pd.concat(res_tab, axis=1).round(4).to_string())

# ---------------- (D) importance weighting
F_ALL = F_SMALL + ["unc_share", "pstd_mean", "flip_share", "mid_k_sh", "kflip_sh", "near_d_pk", "err_k_pk", "err_d_pk", "unc_share_L",
                   "kept_jit", "kept_wmean", "kept_zfrac", "zunc_k_sh", "iso_k_sh", "dup_k_sh", "col_k_sh", "trk_sur_abs", "cnt_off",
                   "nk_std", "lkept", "lnwin", "empty_share", "f_mean", "flip_pw", "unc_pw", "W"]
for d in (sv, st):
    d["lkept"] = np.log1p(d.kept_pw); d["lnwin"] = np.log1p(d.n_win)
SPREAD = ["kstd_mean", "pstd_mean", "flip_share", "kflip_sh", "flip_pw"]
po = res_tab  # unused
p_oof_k = oof(F_SMALL, "kfold")
def iw(feats, C=0.1, label=""):
    Xd = pd.concat([sv[feats], st[feats]]).fillna(0).values; yd = np.r_[np.zeros(len(sv)), np.ones(len(st))]
    pdm = np.zeros(len(yd))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(Xd, yd):
        c = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)); c.fit(Xd[a], yd[a]); pdm[b] = c.predict_proba(Xd[b])[:, 1]
    auc = roc_auc_score(yd, pdm)
    pv = np.clip(pdm[:len(sv)], 0.02, 0.98); w = pv / (1 - pv); w = w / w.mean()
    ess = w.sum() ** 2 / (w ** 2).sum(); est = np.average(y, weights=w)
    rng = np.random.default_rng(1); bs = []
    for b in range(2000):
        ix = rng.integers(0, len(sv), len(sv)); bs.append(np.average(y[ix], weights=w[ix]))
    dr = pt.mean() + np.average(y - p_oof_k, weights=w)
    top = np.argsort(-w)[:20]
    print(f"(D) IW {label:38s} AUC {auc:.3f} | IW mean {est:.4f} (bootstrap SE {np.std(bs):.4f}, ESS {ess:.0f}) | DR {dr:.4f} | "
          f"top-20 weights hold {w[top].sum() / w.sum():.1%} of weight, their mean s {y[top].mean():.3f} (modes {pd.Series(sv['mode'].values[top]).value_counts().to_dict()})")
    return w
w_all = iw(F_ALL, label="all 42 features (analyst)")
iw([f for f in F_ALL if f not in SPREAD], label="minus member-spread features")
iw(["m_bw", "m_pal", "m_rgba", "lfam", "unf"], label="mode + familiarity only")
iw(["m_bw", "m_pal", "m_rgba", "lfam", "unf", "exp_err_pw", "clean_share", "kf_mean", "lcand"], label="mode + fam + 4 confidence stats")
# where do the analyst-IW weights put the b12 mass?
wv = pd.Series(w_all, index=sv.index)
print("(D) analyst-IW: weight share by cell (b12)  vs  test share:")
ws = wv.groupby(cellv.values).sum() / wv.sum(); ts = cellt.value_counts(normalize=True)
print(pd.DataFrame({"b12_share": cellv.value_counts(normalize=True), "IW_weight_share": ws, "test_share": ts, "b12_mean_s": pd.Series(y, index=sv.index).groupby(cellv.values).mean()}).round(3).to_string())

# ---------------- (E) consistency with the board (random 300-well public subset assumed)
sd_w = np.sqrt(np.var(pt) + np.var(y - p_oof_k)); se_pub = sd_w * np.sqrt(1 / 300 - 1 / 1000)
print(f"(E) per-well SD on test (predicted + OOF residual) {sd_w:.4f} -> SE of public-300 mean around the full mean {se_pub:.4f}")
for nm, e in [("mode-reweighted", rew), ("cells mxu", 0.9025), ("ridge_small", 0.8981), ("lgb_small", 0.9082), ("strat DR", 0.8985), ("IW (analyst)", 0.8625), ("global DR (analyst)", 0.8779), ("kNN raw", 0.9166)]:
    print(f"(E) {nm:22s} {e:.4f}: board - estimate {0.9070 - e:+.4f} = {(0.9070 - e) / se_pub:+.1f} SE")
