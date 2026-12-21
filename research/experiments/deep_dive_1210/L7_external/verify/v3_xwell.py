"""Verify L7-F3 (cross-well look-alike smoothing). Re-implements f_nb with the analyst's design (same features/scales,
same-family other-well kNN, Gaussian weights) in vectorised form, then:
 (a) AUCs of f, f_nb, blend on counted labelled rows;
 (b) a STRONGER test than a fixed blend: grouped-by-well 5-fold logistic stacking on [logit f] vs [logit f, logit f_nb, has_nb]
     -> out-of-fold AUC, log-loss and wrong decisions at the threshold that matches f's kept share;
 (c) how many look-alike rows exist for unfamiliar wells (where F4 says the risk is)."""
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
V = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "ya", "k", "f", "counted", "paired", "x_mean", "c_r", "c_g", "c_b", "w_mean", "x_std"])
tags = pd.read_parquet("/workspace/scratch/tiff/tags.parquet"); tags["id"] = tags.id.astype(str)
man = pd.read_csv("/workspace/rogii/data/train_manifest.csv", dtype={"id": str}); part = dict(zip(man.id, man.part))
tags["part"] = tags.id.map(part).fillna("test"); tags["m"] = tags["mode"].map({"RGB": "rgb", "RGBA": "rgba", "1": "bw", "L": "gray", "P": "pal"})
cnt = tags[tags.part.isin([f"b{i:02d}" for i in range(1, 12)])].groupby(["W", "m"]).size(); info = tags.set_index("id")
V["id"] = V.id.astype(str); V["fam_key"] = V.id.map(lambda i: f"{info.at[i,'m']}_{info.at[i,'W']}")
V["famn"] = V.id.map(lambda i: cnt.get((info.at[i, "W"], info.at[i, "m"]), 0))
Z = np.nan_to_num(np.c_[V.x_mean / 24.0, V.c_r / 40.0, V.c_g / 40.0, V.c_b / 40.0, V.w_mean / 2.0, np.log1p(V.x_std) / 0.5])
f = V.f.values; ids = V.id.values; fnb = np.full(len(V), np.nan)
for key, idx in V.groupby("fam_key").indices.items():
    if len(np.unique(ids[idx])) < 2: continue
    k = min(40, len(idx)); dist, nb = NearestNeighbors(n_neighbors=k).fit(Z[idx]).kneighbors(Z[idx])
    gid = ids[idx][nb]; other = gid != ids[idx][:, None]
    # first 15 other-well neighbours per row (in distance order)
    rank = np.cumsum(other, axis=1); sel = other & (rank <= 15)
    w = np.exp(-0.5 * dist ** 2) * sel; w = np.where(w > 0.05, w, 0.0)
    ws = w.sum(1); fn = (w * f[idx][nb]).sum(1) / np.where(ws > 0, ws, 1)
    fnb[idx] = np.where(ws > 0, fn, np.nan)
has = ~np.isnan(fnb)
old = pd.read_parquet("/workspace/scratch/diag/L7_external/m4_xwell_table.parquet")
oldnb = (old.xw_15.values - 0.85 * old.f.values) / 0.15
print("rows with look-alikes %.3f (analyst 0.869); wells %d (analyst 358); max |f_nb - analyst f_nb| on rows with look-alikes %.2e"
      % (has.mean(), V.id[has].nunique(), np.nanmax(np.abs(fnb[has] - oldnb[has]))))
L = V[(V.counted == 1) & V.paired.notna()].copy(); L["fnb"] = fnb[L.index]; L["has"] = ~L.fnb.isna(); y = L.paired.values.astype(int)
h = L.has.values
print("(a) AUC on counted rows with look-alikes (n=%d): f %.4f | f_nb %.4f | 0.75f+0.25fnb %.4f" % (h.sum(), roc_auc_score(y[h], L.f[h]), roc_auc_score(y[h], L.fnb[h]), roc_auc_score(y[h], 0.75 * L.f[h] + 0.25 * L.fnb[h])))
print("    counted labelled rows of unfamiliar wells (famn<20): %d, with look-alikes %d (%.3f)" % ((L.famn < 20).sum(), ((L.famn < 20) & h).sum(), ((L.famn < 20) & h).sum() / max(1, (L.famn < 20).sum())))
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
X0 = lg(L.f.values)[:, None]; X1 = np.c_[lg(L.f.values), np.where(h, lg(np.nan_to_num(L.fnb.values, nan=0.5)), 0.0), h.astype(float), h * lg(L.f.values)]
oof0 = np.zeros(len(L)); oof1 = np.zeros(len(L)); coefs = []
for tr, te in GroupKFold(5).split(X0, y, L.id.values):
    m0 = LogisticRegression(C=1.0, max_iter=1000).fit(X0[tr], y[tr]); oof0[te] = m0.predict_proba(X0[te])[:, 1]
    m1 = LogisticRegression(C=1.0, max_iter=1000).fit(X1[tr], y[tr]); oof1[te] = m1.predict_proba(X1[te])[:, 1]; coefs.append(m1.coef_[0])
print("(b) grouped 5-fold stacking, all counted labelled rows (n=%d): AUC f-only %.5f vs f+f_nb %.5f | log-loss %.5f vs %.5f" % (len(L), roc_auc_score(y, oof0), roc_auc_score(y, oof1), log_loss(y, oof0), log_loss(y, oof1)))
print("    mean coefficients [logit f, logit f_nb, has, has*logit f]:", np.round(np.mean(coefs, 0), 3))
for nm, o in (("f-only", oof0), ("f+f_nb", oof1)):
    t = np.quantile(o, 1 - (L.f.values >= .35).mean())
    print(f"    {nm}: wrong decisions at equal kept share {int(((o >= t) != (y == 1)).sum())} (raw f at 0.35: {int(((L.f.values >= .35) != (y == 1)).sum())})")
uh = h & (L.famn.values < 20)
if uh.sum() > 50: print("    unfamiliar rows with look-alikes (n=%d): AUC f-only %.4f vs f+f_nb %.4f" % (uh.sum(), roc_auc_score(y[uh], oof0[uh]), roc_auc_score(y[uh], oof1[uh])))
