"""VERIFY L8-1 (light): hybrid stratified DR.  Test wells whose family HAS b12 wells get the b12 OOF residual of random
KFold (family seen, as for the final predictor); test wells whose family has NO b12 well get the residual of GroupKFold
by family (family unseen, as for the final predictor).  Residuals per mode x familiarity cell, shrunk (k = 10) towards the
mean residual of the same CV scheme.  Ridge alpha 50 on the analyst's F_SMALL; 10 repetitions; bootstrap of b12 wells.
Also: precision-weighted combination of the board (random 300-well public subset) and the b12-based estimate."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import KFold, GroupKFold
A = "/workspace/scratch/diag/L8_testside"
sv = pd.read_parquet(f"{A}/wellstats_val.parquet"); st = pd.read_parquet(f"{A}/wellstats_test.parquet")
for d in (sv, st):
    for m in ("bw", "pal", "rgba"):
        d["m_" + m] = (d["mode"] == m).astype(float)
    d["lcand"] = np.log1p(d.cand_pw); d["fk"] = d["mode"] + "_" + d.W.astype(int).astype(str)
    d["cell"] = d["mode"].replace({"gray": "bw"}) + "_" + np.where(d.fam < 20, "unf", "fam")
st.loc[st["mode"] == "gray", "m_bw"] = 1.0
F = ["exp_err_pw", "ek_pw", "ed_pw", "clean_share", "kf_mean", "fmax_mean", "kept_qual_L", "frag_k_sh", "lcand", "kstd_mean", "cnt_dev", "lfam", "unf", "m_bw", "m_pal", "m_rgba"]
y = sv.s.values; X = sv[F].fillna(0).values; Xt = st[F].fillna(0).values
def ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=50.0))
def oof(kind, reps=10):
    P = np.zeros((reps, len(y)))
    for r in range(reps):
        if kind == "k":
            it = KFold(5, shuffle=True, random_state=r).split(X)
        else:
            u = np.unique(sv.fk); perm = dict(zip(u, np.random.default_rng(r).permutation(len(u))))
            it = GroupKFold(5).split(X, groups=sv.fk.map(perm).values)
        for a, b in it:
            m = ridge(); m.fit(X[a], y[a]); P[r, b] = np.clip(m.predict(X[b]), 0, 1)
    return P.mean(0)
m = ridge(); m.fit(X, y); pt = np.clip(m.predict(Xt), 0, 1)
rk = y - oof("k"); rg = y - oof("g")
seen = st.fk.isin(set(sv.fk)).values
print(f"test wells in families with b12 wells: {seen.sum()}, without: {(~seen).sum()}; mean OOF residual KFold {rk.mean():+.4f}, GroupKFold(family) {rg.mean():+.4f}")
print("cell composition of the unseen-family test wells:", st.cell[~seen].value_counts().to_dict())
def dr(rk_, rg_, cells_v, k=10.0):
    tot = 0.0
    for c in st.cell.unique():
        iv = cells_v == c
        for flag, r_ in ((True, rk_), (False, rg_)):
            it = (st.cell.values == c) & (seen == flag)
            if not it.any():
                continue
            corr = (r_[iv].sum() + k * r_.mean()) / (iv.sum() + k)
            tot += it.sum() * (pt[it].mean() + corr)
    return tot / len(st)
e = dr(rk, rg, sv.cell.values); ek = dr(rk, rk, sv.cell.values); eg = dr(rg, rg, sv.cell.values)
rng = np.random.default_rng(3); bs = []
for b in range(1000):
    ix = rng.integers(0, len(y), len(y)); bs.append(dr(rk[ix], rg[ix], sv.cell.values[ix]))
se = np.std(bs)
print(f"plain regression {pt.mean():.4f} | DR KFold-only {ek:.4f} | DR GroupKFold-only {eg:.4f} | HYBRID DR {e:.4f} (bootstrap SE over b12 wells {se:.4f}; model choice adds more)")
# precision-weighted combination with the board
for est, se_e in ((e, max(se, 0.010)), (0.902, 0.012), (0.902, 0.010)):
    for se_b in (0.0068, 0.0079):
        wb = 1 / se_b ** 2; we = 1 / se_e ** 2; full = (wb * 0.9070 + we * est) / (wb + we); sdf = 1 / np.sqrt(wb + we)
        priv = full + (full - 0.9070) * 300 / 700; sdp = sdf * 1000 / 700
        print(f"estimate {est:.4f} (SE {se_e:.4f}) + board 0.9070 (SE {se_b:.4f}): full-test mean {full:.4f} +- {sdf:.4f} | expected private {priv:.4f} +- {sdp:.4f} "
              f"(shift vs public {100 * (priv - 0.9070):+.2f} pt)")
