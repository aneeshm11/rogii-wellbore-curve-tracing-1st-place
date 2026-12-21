"""VERIFY (light): (a) oracle-ladder gains of the fused pipeline re-weighted to the TEST mix of mode x familiarity cells
(what the analyst's bleed map lacks: which ERROR CLASS holds the test-side loss), with a well bootstrap;
(b) L8-4 numbers: worst-10 % loss share and predicted-worst capture; extrapolation rgb/rgba -> bw/pal with a bootstrap SE;
(c) L8-5: an upper bound of the public-board SD of the 14-vs-15 difference from the actual per-well disagreement on test;
(d) breakthrough candidate 1 feasibility: scanned training wells / families in b01-b11."""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
A = "/workspace/scratch/diag/L8_testside"
pd.set_option("display.width", 220)
sv = pd.read_parquet(f"{A}/val_wells_pred.parquet"); st = pd.read_parquet(f"{A}/test_wells_pred.parquet")
d = pd.read_parquet("/workspace/scratch/diag/L2_lossmap/ladder_f/ladder_f_0.35.parquet")
V = ["base", "-xleak", "-off", "-dup", "-partial", "+dropped", "selection", "geometry", "sel+geo", "sel+geo+cover"]
pw = d.groupby("id")[V].mean().reindex(sv.index)
cv = sv["mode"].replace({"gray": "bw"}) + "_" + np.where(sv.fam < 20, "unf", "fam"); ct = st["mode"].replace({"gray": "bw"}) + "_" + np.where(st.fam < 20, "unf", "fam")
nt = ct.value_counts()
P_ = {"bw": 0.192, "pal": 0.184, "rgb": 0.573, "rgba": 0.051}
def est(pw_, cv_):
    g = pw_.groupby(cv_.values).mean(); ok = [k for k in nt.index if k in g.index]
    return (g.loc[ok].mul(nt[ok], axis=0)).sum() / nt[ok].sum()
def est_mode(pw_, m_):
    g = pw_.groupby(m_.values).mean(); return sum(P_[k] * g.loc[k] for k in P_) / sum(P_.values())
e = est(pw, cv); em = est_mode(pw, sv["mode"]); pl = pw.mean()
rng = np.random.default_rng(0); bs = []
idx = {c: np.flatnonzero(cv.values == c) for c in cv.unique()}
for b in range(1000):
    ix = np.concatenate([rng.choice(v, len(v)) for v in idx.values()]); bs.append(est(pw.iloc[ix], cv.iloc[ix]))
bs = pd.DataFrame(bs)
out = pd.DataFrame({"b12_plain_gain": (pl - pl.base) * 100, "mode_rew_gain": (em - em.base) * 100, "test_cell_rew_gain": (e - e.base) * 100,
                    "test_cell_rew_SE": (bs.sub(bs.base, axis=0)).std() * 100})
print(f"(a) base: b12 plain {pl.base:.4f} | mode-reweighted {em.base:.4f} | test-cell-reweighted {e.base:.4f}")
print("(a) oracle gain of each repair alone (points), b12 plain vs mode-reweighted vs re-weighted to the test mode x familiarity mix:")
print(out.round(2).to_string())
# (b) worst-10 % and extrapolation
l = 1 - sv.s; n10 = int(round(0.1 * len(sv)))
print(f"\n(b) actual-worst 10 % ({n10} wells) hold {l.sort_values(ascending=False).head(n10).sum() / l.sum():.1%} of the loss; predicted-worst 10 % hold {l[sv.pred_oof.sort_values().index[:n10]].sum() / l.sum():.1%}")
F12 = ["exp_err_pw", "ek_pw", "ed_pw", "clean_share", "kf_mean", "fmax_mean", "kept_qual_L", "frag_k_sh", "lcand", "kstd_mean", "cnt_dev", "lfam"]
sv["lcand"] = np.log1p(sv.cand_pw)
Atr = sv["mode"].isin(["rgb", "rgba"]).values; Bte = ~Atr
gaps = []
for b in range(500):
    ia = rng.choice(np.flatnonzero(Atr), Atr.sum()); ib = rng.choice(np.flatnonzero(Bte), Bte.sum())
    m = make_pipeline(StandardScaler(), Ridge(alpha=50.0)); m.fit(sv.iloc[ia][F12].fillna(0).values, sv.s.values[ia])
    p = np.clip(m.predict(sv.iloc[ib][F12].fillna(0).values), 0, 1)
    deficit = sv.s.values[ia].mean() - sv.s.values[ib].mean(); captured = sv.s.values[ia].mean() - p.mean()
    gaps.append((p.mean() - sv.s.values[ib].mean(), deficit, captured / deficit if deficit > 0 else np.nan))
gaps = np.array(gaps)
print(f"(b) fit on rgb/rgba -> predict bw/pal (ridge a=50, 12 feats, 500 bootstraps): predicted - actual {gaps[:, 0].mean() * 100:+.2f} pt (SD {gaps[:, 0].std() * 100:.2f}); "
      f"deficit {gaps[:, 1].mean() * 100:.2f} pt (SD {gaps[:, 1].std() * 100:.2f}); share captured median {np.nanmedian(gaps[:, 2]):.2f}, 90 % interval [{np.nanquantile(gaps[:, 2], 0.05):.2f}, {np.nanquantile(gaps[:, 2], 0.95):.2f}]")
# (c) bound for the 14-vs-15 public SD
for nm in ("agree_14_15", "agree_11_12"):
    a = pd.read_parquet(f"/workspace/scratch/geo/{nm}.parquet"); dis = (1 - a.agree).clip(lower=0)
    rms = np.sqrt((dis ** 2).mean())
    print(f"(c) {nm}: rms per-well disagreement {rms:.4f} -> if |score difference| <= disagreement, SD(public - full) <= {rms * np.sqrt(1 / 300 - 1 / 1000) * 100:.3f} pt, SD(public - private) <= {rms * np.sqrt(1 / 300 + 1 / 700) * 100:.3f} pt")
# (d) scanned training wells
w = data.wells_table(); tr = w[w.part != "b12"].copy(); tr["fk"] = tr["mode"] + "_" + tr.W.astype(int).astype(str)
sc = tr[tr["mode"].isin(["bw", "pal"])]
fs = sc.groupby("fk").size().sort_values(ascending=False)
print(f"\n(d) b01-b11: {len(tr)} wells, scanned (bw/pal) {len(sc)} ({len(sc) / len(tr):.1%}) in {len(fs)} families; largest families {fs.head(5).to_dict()}; "
      f"half the families by a random draw hold on average {np.mean([fs.sample(frac=0.5, random_state=r).sum() for r in range(200)]):.0f} wells "
      f"({np.mean([fs.sample(frac=0.5, random_state=r).sum() for r in range(200)]) / len(tr):.1%} of training wells)")
