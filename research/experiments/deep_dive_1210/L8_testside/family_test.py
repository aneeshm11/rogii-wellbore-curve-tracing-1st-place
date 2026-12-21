"""L8: the test set through our own predictions, aggregated by scan family (width, mode), familiarity and mode; where the
PREDICTED test loss sits and whether b12 represents it; kept-count diagnostics against the annotators' typical count per
family (training wells); agreement between our own submission files.  Light job: python family_test.py"""
import sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
OUT = "/workspace/scratch/diag/L8_testside"
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
sv = pd.read_parquet(f"{OUT}/wellstats_val.parquet"); st = pd.read_parquet(f"{OUT}/wellstats_test.parquet")
pt = pd.read_parquet(f"{OUT}/pred_test.parquet"); pv = pd.read_parquet(f"{OUT}/pred_val_oof.parquet")
fc = pd.read_parquet(f"{OUT}/famcount.parquet").set_index(["W", "mode"]); ann = pd.read_parquet(f"{OUT}/ann_pw_all.parquet")
M = ["ridge_small", "ridge_all", "lgb_small", "lgb_all"]
pt["pred"] = pt[M].mean(1); pt["pred_lo"] = pt[M].min(1); pt["pred_hi"] = pt[M].max(1)
pv["pred"] = pv[["small ridge a=50", "all ridge a=200", "small lgb", "all lgb"]].mean(1)
print(f"ensemble OOF on b12: R2 {1 - np.mean((pv.pred - pv.s) ** 2) / np.var(pv.s):.3f} spearman {spearmanr(pv.pred, pv.s).correlation:.3f}")
print(f"TEST predicted mean: ensemble {pt.pred.mean():.4f} | per model " + " ".join(f"{m} {pt[m].mean():.4f}" for m in M) + f" | mode x fam only {pt.modefam.mean():.4f}")
# --- familiarity bins and modes
def fbin(f):
    return pd.cut(f, [-1, 0, 4, 19, 99, 10 ** 9], labels=["0", "1-4", "5-19", "20-99", "100+"])
st["fbin"] = fbin(st.fam); sv["fbin"] = fbin(sv.fam); pt["fbin"] = st.fbin
sv["pred_oof"] = pv.pred
g1 = pt.groupby("fbin").agg(n_test=("pred", "size"), pred=("pred", "mean"), lo=("pred_lo", "mean"), hi=("pred_hi", "mean"))
g1["loss_pts"] = pt.groupby("fbin").pred.apply(lambda s: (1 - s).sum() / 10.0)
g2 = sv.groupby("fbin").agg(n_b12=("s", "size"), b12_actual=("s", "mean"), b12_oofpred=("pred_oof", "mean"))
print("\nby familiarity (training wells with the same width and mode):"); print(g1.join(g2).round(4).to_string())
g1 = pt.groupby("mode").agg(n_test=("pred", "size"), pred=("pred", "mean"), lo=("pred_lo", "mean"), hi=("pred_hi", "mean"))
g1["loss_pts"] = pt.groupby("mode").pred.apply(lambda s: (1 - s).sum() / 10.0)
g2 = sv.groupby("mode").agg(n_b12=("s", "size"), b12_actual=("s", "mean"), b12_oofpred=("pred_oof", "mean"))
print("\nby mode:"); print(g1.join(g2).round(4).to_string())
# mode x familiarity cells
pt["unf"] = (st.fam < 20).astype(int); sv["unf_"] = (sv.fam < 20).astype(int)
g1 = pt.groupby(["mode", "unf"]).agg(n_test=("pred", "size"), pred=("pred", "mean"))
g1["loss_pts"] = pt.groupby(["mode", "unf"]).pred.apply(lambda s: (1 - s).sum() / 10.0)
g2 = sv.groupby(["mode", "unf_"]).agg(n_b12=("s", "size"), b12_actual=("s", "mean"), b12_oofpred=("pred_oof", "mean")); g2.index.names = ["mode", "unf"]
print("\nby mode x unfamiliar (<20):"); print(g1.join(g2).round(4).to_string())
# --- families
st["fam_key"] = st["mode"] + "_" + st.W.astype(int).astype(str); sv["fam_key"] = sv["mode"] + "_" + sv.W.astype(int).astype(str)
pt["fam_key"] = st.fam_key
F = pt.groupby("fam_key").agg(n_test=("pred", "size"), pred=("pred", "mean"), pred_lo=("pred_lo", "mean"), pred_hi=("pred_hi", "mean"), n_train=("fam", "first"))
F["loss_pts"] = pt.groupby("fam_key").pred.apply(lambda s: (1 - s).sum() / 10.0)
B = sv.groupby("fam_key").agg(n_b12=("s", "size"), b12_actual=("s", "mean"), b12_oofpred=("pred_oof", "mean"))
F = F.join(B); F["n_b12"] = F.n_b12.fillna(0).astype(int)
T = st.groupby("fam_key").agg(clean=("clean_share", "mean"), unc=("unc_share", "mean"), exp_err_pw=("exp_err_pw", "mean"), kin_pw=("kin_pw", "mean"), cand_pw=("cand_pw", "mean"),
                              empty=("empty_share", "mean"), cnt_dev=("cnt_dev", "mean"))
F = F.join(T).sort_values("loss_pts", ascending=False)
F["cum_share"] = F.loss_pts.cumsum() / F.loss_pts.sum()
print(f"\n{len(F)} test families; predicted loss total {F.loss_pts.sum():.2f} pt; families with a b12 well: {int((F.n_b12 > 0).sum())} holding "
      f"{F[F.n_b12 > 0].n_test.sum()} test wells and {F[F.n_b12 > 0].loss_pts.sum():.2f} pt; families with >= 5 b12 wells: {F[F.n_b12 >= 5].n_test.sum()} test wells, {F[F.n_b12 >= 5].loss_pts.sum():.2f} pt")
print("test wells in families WITHOUT any b12 well: %d (%.2f pt of predicted loss); without any training well: %d (%.2f pt)" % (
    F[F.n_b12 == 0].n_test.sum(), F[F.n_b12 == 0].loss_pts.sum(), F[F.n_train == 0].n_test.sum(), F[F.n_train == 0].loss_pts.sum()))
print("\ntop 30 families by predicted loss mass:"); print(F.head(30).round(3).to_string())
# concentration: wells
pt["loss"] = 1 - pt.pred
q = pt.sort_values("loss", ascending=False)
for k in (50, 100, 200, 300):
    print(f"worst-predicted {k} test wells hold {q.loss.head(k).sum() / q.loss.sum():.1%} of the predicted loss; they are {(st.loc[q.index[:k], 'unf'] == 1).mean():.0%} unfamiliar, "
          f"{st.loc[q.index[:k], 'mode'].isin(['bw', 'pal', 'gray']).mean():.0%} scanned (bw/pal/gray)")
# --- kept counts against the annotators' typical count for the family
def famexp(d):
    k = list(zip(d.W.astype(int), d["mode"]))
    return np.array([fc.ann_pw_fam.get(x, np.nan) for x in k]), np.array([fc.n_tr.get(x, 0) for x in k])
sv["ann_fam"], sv["ntr_fam"] = famexp(sv); st["ann_fam"], st["ntr_fam"] = famexp(st)
for d in (sv, st):
    d["r_fam"] = np.where(d.ntr_fam >= 3, d.kin_pw / d.ann_fam, np.nan)
sv["r_true"] = sv.kin_pw / sv.lab_ann_pw
ok = sv.r_fam.notna()
print(f"\nb12: kept-in-zone per window / annotators' count. True ratio: median {sv.r_true.median():.3f}, |log| > log 1.5 in {(np.abs(np.log(sv.r_true)) > np.log(1.5)).mean():.1%} of wells "
      f"(score {sv[np.abs(np.log(sv.r_true)) > np.log(1.5)].s.mean():.3f} vs {sv[np.abs(np.log(sv.r_true)) <= np.log(1.5)].s.mean():.3f}); "
      f"family-expected ratio (families with >= 3 training wells, {ok.sum()} wells): median {sv.r_fam[ok].median():.3f}, corr(log r_fam, log r_true) "
      f"{np.corrcoef(np.log(sv.r_fam[ok]), np.log(sv.r_true[ok]))[0, 1]:.3f}")
for lo, hi in [(0, 0.67), (0.67, 0.85), (0.85, 1.15), (1.15, 1.5), (1.5, 99)]:
    a = sv[ok & (sv.r_fam >= lo) & (sv.r_fam < hi)]; b = st[(st.r_fam >= lo) & (st.r_fam < hi)]
    print(f"  r_fam in [{lo}, {hi}): b12 {len(a)} wells score {a.s.mean():.3f} (true ratio median {a.r_true.median():.2f}) | test {len(b)} wells, predicted {pt.loc[b.index, 'pred'].mean():.3f}")
print(f"  test wells without a usable family count (< 3 training wells): {st.r_fam.isna().sum()}")
G = st[st.r_fam.notna()].groupby("fam_key").agg(n=("r_fam", "size"), r_med=("r_fam", "median"), kin_pw=("kin_pw", "mean"), ann_fam=("ann_fam", "first"), ntr=("ntr_fam", "first"))
G = G[G.n >= 4].join(F[["pred", "n_b12", "b12_actual"]])
print("\ntest families (>= 4 test wells) whose kept count per window is far from the training annotators' count (median ratio < 0.8 or > 1.25):")
print(G[(G.r_med < 0.8) | (G.r_med > 1.25)].sort_values("r_med").round(3).to_string())
Gv = sv[sv.r_fam.notna()].groupby("fam_key").agg(n=("r_fam", "size"), r_med=("r_fam", "median"), rt_med=("r_true", "median"), s=("s", "mean"))
print("\nsame families on b12 (actual):"); print(Gv.loc[[k for k in G[(G.r_med < 0.8) | (G.r_med > 1.25)].index if k in Gv.index]].round(3).to_string())
# --- agreement between our own submission files
for nm in ("agree_14_15", "agree_11_12"):
    a = pd.read_parquet(f"/workspace/scratch/geo/{nm}.parquet"); a["dis"] = 1 - a.agree
    j = a.join(pt[["pred", "fam_key", "fbin"]]).join(st[["clean_share", "exp_err_pw", "unc_share"]])
    j["dec"] = pd.qcut(j.pred.rank(method="first"), 10, labels=False)
    print(f"\n{nm}: mean disagreement {j.dis.mean():.4f} | spearman(disagreement, predicted loss) {spearmanr(j.dis, 1 - j.pred).correlation:.3f} | "
          f"spearman(disagreement, exp_err_pw) {spearmanr(j.dis, j.exp_err_pw).correlation:.3f} | wells identical {(j.agree >= 0.999).mean():.2f}")
    d = j.groupby("dec").agg(n=("dis", "size"), pred=("pred", "mean"), dis=("dis", "mean"))
    d["dis_share"] = j.groupby("dec").dis.sum() / j.dis.sum()
    print("  by decile of predicted score (0 = worst):"); print(d.round(4).T.to_string())
    f = j.groupby("fam_key").agg(n=("dis", "size"), dis=("dis", "mean"), pred=("pred", "mean"))
    f["dis_mass"] = j.groupby("fam_key").dis.sum() / j.dis.sum()
    f = f.join(F[["loss_pts", "n_b12", "n_train"]]).sort_values("dis_mass", ascending=False)
    print("  families holding the most disagreement:"); print(f.head(12).round(4).to_string())
    top = set(F.head(15).index); print(f"  share of the disagreement in the 15 families with the largest predicted loss: {f.loc[[k for k in f.index if k in top]].dis_mass.sum():.1%} "
                                       f"(they hold {F.head(15).n_test.sum()} wells, {F.head(15).loss_pts.sum() / F.loss_pts.sum():.1%} of predicted loss)")
st.join(pt[["pred", "pred_lo", "pred_hi"] + M + ["modefam"]]).to_parquet(f"{OUT}/test_wells_pred.parquet"); F.to_parquet(f"{OUT}/test_families.parquet")
sv.to_parquet(f"{OUT}/val_wells_pred.parquet")
