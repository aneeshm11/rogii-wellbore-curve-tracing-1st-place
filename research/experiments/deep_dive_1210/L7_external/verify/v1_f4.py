"""Verify L7-F4 (validation blind spot). Independent re-derivation:
(1) test-well coverage by (mode, width) families in b12 / b01-b11 (own code, cross-checked against data.wells_table modes);
(2) share of the test's unlabeled expected keep/drop error in poorly covered families, weighted as the METRIC weights it
    (each well counts once: mean over wells of per-window error), not by raw row sums as in m5;
(3) is the proxy (expected wrong decisions per window from f over ALL rows) predictive of the realised per-well loss
    1 - s (official metric, submission 15) on b12? If yes, what does it predict for the test mean vs b12 reweighted?
(4) b12 scores reweighted to the test mode x familiarity mix vs the board (0.9070)."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
from scipy.stats import spearmanr, pearsonr
P = data.TEST_MODE_P
wt = data.wells_table().set_index("id")
tags = pd.read_parquet("/workspace/scratch/tiff/tags.parquet"); tags["id"] = tags["id"].astype(str)
man = pd.read_csv("/workspace/rogii/data/train_manifest.csv", dtype={"id": str}); part = dict(zip(man.id, man.part))
tags["part"] = tags.id.map(part).fillna("test")
tags["m"] = tags["mode"].map({"RGB": "rgb", "RGBA": "rgba", "1": "bw", "L": "gray", "P": "pal"})
# cross-check the mode mapping against the project's wells table for train wells
j = tags.set_index("id").join(wt[["mode"]].rename(columns={"mode": "m_proj"}), how="inner")
print("mode mapping agreement with data.wells_table on %d wells: %.4f" % (len(j), (j.m == j.m_proj).mean()))
print("parts:", tags.part.value_counts().sort_index().to_dict())
tr = tags[tags.part.isin([f"b{i:02d}" for i in range(1, 12)])].groupby(["m", "W"]).size()
b12 = tags[tags.part == "b12"].groupby(["m", "W"]).size()
info = tags.set_index("id")
def fam_cols(ids):
    m = info.loc[ids, "m"].values; W = info.loc[ids, "W"].values
    return pd.DataFrame({"m": m, "W": W, "nb12": [b12.get((a, b), 0) for a, b in zip(m, W)],
                         "ntr": [tr.get((a, b), 0) for a, b in zip(m, W)]}, index=ids)
tid = tags[tags.part == "test"].id.values
FT = fam_cols(tid)
FT["cov"] = pd.cut(FT.nb12, [-1, 0, 2, 9, 10**6], labels=["0", "1-2", "3-9", ">=10"])
print("\n(1) test wells by b12 family coverage:"); print(FT.groupby("cov", observed=True).agg(n=("nb12", "size"), unf_train=("ntr", lambda s: (s < 20).mean())).assign(share=lambda d: d.n / d.n.sum()).round(3).to_string())
# (2) expected error per well
V = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "ya", "f", "counted", "paired"])
T = pd.read_parquet("/workspace/scratch/diag/shared/best_test_table.parquet", columns=["id", "ya", "f_raw"]).rename(columns={"f_raw": "f"})
for D in (V, T):
    D["id"] = D.id.astype(str); D["err"] = np.where(D.f < .35, D.f, 1 - D.f)
def per_well(D):
    return D.groupby("id").agg(err=("err", "sum"), nwin=("ya", "nunique"), nrow=("err", "size")).assign(epw=lambda d: d.err / d.nwin)
Wt = per_well(T).join(FT); Wv = per_well(V).join(fam_cols(per_well(V).index.values))
lo = Wt.nb12 <= 2
print("\n(2) share of test expected error in families with <= 2 b12 wells: row-sum weighting (analyst) %.3f | equal-well weighting (metric) %.3f | share of wells %.3f"
      % (Wt.err[lo].sum() / Wt.err.sum(), Wt.epw[lo].sum() / Wt.epw.sum(), lo.mean()))
print("    windows per well: poorly covered %.1f vs others %.1f" % (Wt.nwin[lo].mean(), Wt.nwin[~lo].mean()))
lo0 = Wt.nb12 == 0
print("    same for families with 0 b12 wells: row-sum %.3f | equal-well %.3f | wells %.3f" % (Wt.err[lo0].sum() / Wt.err.sum(), Wt.epw[lo0].sum() / Wt.epw.sum(), lo0.mean()))
# (3) proxy validity on b12
s = pd.read_parquet("/workspace/scratch/dec/best15_f_0.35.parquet").s
Wv = Wv.join(s.rename("s"), how="inner"); Wv["loss"] = 1 - Wv.s
L = V[(V.counted == 1) & V.paired.notna()].copy(); L["wrong"] = ((L.f >= .35) != (L.paired == 1)).astype(float)
real = L.groupby("id").agg(wrong=("wrong", "sum"), nwin_c=("ya", "nunique")); real["wpw"] = real.wrong / real.nwin_c
Wv = Wv.join(real, how="left")
print("\n(3) b12, per well (n=%d): proxy epw (all rows, no labels) vs realised loss 1-s: Spearman %.3f Pearson %.3f | proxy vs realised wrong decisions per counted window: Spearman %.3f"
      % (len(Wv), spearmanr(Wv.epw, Wv.loss)[0], pearsonr(Wv.epw, Wv.loss)[0], spearmanr(Wv.epw, Wv.wpw.fillna(0))[0]))
b = np.polyfit(Wv.epw, Wv.loss, 1); print("    OLS loss = %.4f * epw + %.4f" % (b[0], b[1]))
mv = Wv.index.map(wt["mode"]); Wv["mode"] = mv
nm = Wv["mode"].value_counts(); w_rw = np.array([P[x] / nm[x] for x in Wv["mode"]]); w_rw /= w_rw.sum()
pred_b12_rw = float((np.polyval(b, Wv.epw) * w_rw).sum()); real_b12_rw = float((Wv.loss * w_rw).sum())
pred_test = float(np.polyval(b, Wt.epw).mean())
print("    b12 reweighted loss: realised %.4f, proxy-predicted %.4f | test predicted loss %.4f -> test score %.4f vs b12 reweighted score %.4f (diff %+.2f pt)"
      % (real_b12_rw, pred_b12_rw, pred_test, 1 - pred_test, 1 - real_b12_rw, (real_b12_rw - pred_test) * 100))
# per-mode version of the regression (mode fixed effects)
Wt["mode"] = Wt.index.map(lambda i: info.at[i, "m"])
import numpy.linalg as la
modes = ["bw", "pal", "rgb", "rgba"]
def X(D): return np.c_[D.epw.values, *[(D["mode"] == m).astype(float).values for m in modes]]
coef, *_ = la.lstsq(X(Wv), Wv.loss.values, rcond=None)
Wt2 = Wt[Wt["mode"].isin(modes)]
print("    with mode fixed effects: slope %.4f | test predicted score %.4f (gray wells excluded: %d)" % (coef[0], 1 - float((X(Wt2) @ coef).mean()), (~Wt["mode"].isin(modes)).sum()))
# (4) mode x familiarity reweighting of the realised b12 scores
Wv["fam"] = np.where(Wv.ntr >= 20, "fam", "unf"); Wt["fam"] = np.where(Wt.ntr >= 20, "fam", "unf")
kv = Wv["mode"] + "_" + Wv.fam; kt = Wt["mode"] + "_" + Wt.fam
pt = kt.value_counts(normalize=True); cell = Wv.groupby(kv).s.mean(); ncell = kv.value_counts()
cov = [k for k in pt.index if k in cell.index]
print("\n(4) b12 per-well score by mode x familiarity (n): " + ", ".join(f"{k} {cell[k]:.3f} ({ncell[k]})" for k in sorted(cell.index)))
print("    test cells missing in b12: " + ", ".join(f"{k} {pt[k]:.3f}" for k in pt.index if k not in cell.index))
mf = float(sum(pt[k] * cell[k] for k in cov) / sum(pt[k] for k in cov))
print("    b12 reweighted to test mode x familiarity: %.4f | mode only: %.4f | board 0.9070" % (mf, 1 - real_b12_rw))
fam_only = Wv.groupby("fam").s.mean(); ptf = Wt.fam.value_counts(normalize=True)
print("    familiar / unfamiliar b12 mean: %.4f / %.4f ; test unfamiliar share %.3f vs b12 %.3f" % (fam_only["fam"], fam_only["unf"], ptf["unf"], (Wv.fam == "unf").mean()))
