"""L2 lens, extra diagnostics:
 A. per-window loss on the TEST-weighted scale (n_g bins, first/last vs interior, single-curve wells)
 B. does pseudo-labelled test data transfer familiarity? b12 unfamiliar wells with / without test siblings (same W, mode)
 C. sampling noise of the public board (300 of 1,000) and of paired board differences
 D. robust test estimate: empirical-Bayes shrinkage of (mode x fam) cell means; excluding misregistered wells
 E. official per-well fused vs d10 on the test scale"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L2_lossmap")
from common import *
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
v = pd.read_parquet(f"{OUT}/perwell_b12_full.parquet")
win = pd.read_parquet(f"{OUT}/win_f_annot.parquet").merge(v[["w_test"]], left_on="id", right_index=True)
_, t, _ = tables()
TOT = (v.w_test * v.loss).sum() * 100

# ---------------- A ----------------
win["wt"] = win.w_test / win.nwin
def wt(key, df=win):
    g = df.groupby(key, observed=True)
    o = pd.DataFrame({"windows": g.size(), "wells": g.id.nunique(), "test_weight": g.wt.sum(), "mean_S": g.score.mean(),
                      "loss_pts": g.apply(lambda x: (x.wt * x.loss).sum() * 100), "geo": g.apply(lambda x: (x.wt * x.l_geo).sum() * 100),
                      "miss": g.apply(lambda x: (x.wt * x.l_miss).sum() * 100), "spur": g.apply(lambda x: (x.wt * x.l_spur).sum() * 100)})
    o["loss_rate"] = o.loss_pts / o.test_weight / 100
    o["excess_vs_avg_pts"] = (o.loss_rate - TOT / 100) * o.test_weight * 100
    return o
print(f"predicted test loss {TOT:.3f} pts")
print("\n== A1. TEST-weighted loss by number of annotated curves in the window ==")
print(wt("ng_bin").round(4).to_string())
print("\n== A2. TEST-weighted loss by window position ==")
print(wt("pos").round(4).to_string())
# second / second-last
win["pos2"] = np.where(win.nwin <= 2, "short(<=2)", np.where(win.iw.isin([0]) | (win.iw == win.nwin - 1), "edge", np.where(win.iw.isin([1]) | (win.iw == win.nwin - 2), "edge+1", "interior")))
print(wt("pos2").round(4).to_string())
print("\n== A3. TEST-weighted loss by error pattern of the window ==")
win["pat"] = np.select([(win.missed == 0) & (win.spurious == 0), (win.missed > 0) & (win.spurious == 0), (win.missed == 0) & (win.spurious > 0)],
                       ["count right", "only missed", "only spurious"], "missed+spurious")
print(wt("pat").round(4).to_string())
win["zero"] = win.score < 1e-9
print("\nwindows scoring 0:", int(win.zero.sum()), "in", win[win.zero].id.nunique(), "wells | TEST pts", round((win.wt * win.loss)[win.zero].sum() * 100, 3))
# single-curve WELLS
v["nc_bin"] = pd.cut(v.n_curves, [0, 1, 2, 5, 10, 10**6], labels=["1", "2", "3-5", "6-10", "11+"])
g = v.groupby("nc_bin", observed=True)
print("\n== A4. wells by number of annotated curves (whole well) ==")
print(pd.DataFrame({"wells": g.size(), "mean_s": g.s.mean(), "test_weight": g.w_test.sum(), "test_loss_pts": g.apply(lambda x: (x.w_test * x.loss).sum() * 100),
                    "zero": g.s.apply(lambda x: int((x < 1e-9).sum()))}).round(4).to_string())

# ---------------- B ----------------
print("\n== B. familiarity transfer through pseudo-labelled test wells (b12 wells, fam_n = b01-b11 wells with same W, mode) ==")
v["sib"] = pd.cut(v.fam_test, [-1, 0, 4, 10**6], labels=["0 test sib", "1-4", "5+"])
for lab, sub in (("unfamiliar (<20)", v[v.fam_n < 20]), ("familiar (>=20)", v[v.fam_n >= 20])):
    gg = sub.groupby("sib", observed=True).s
    print(lab, gg.agg(["size", "mean", "median"]).round(4).to_dict("index"))
sub = v[v.fam_n < 20]
for mo in ["bw", "pal", "rgb"]:
    ss = sub[sub["mode"] == mo]
    print(f"  {mo} unfamiliar:", ss.groupby("sib", observed=True).s.agg(["size", "mean"]).round(3).to_dict("index"))
# regression: s ~ log1p(fam_n) + log1p(fam_test) + mode (OLS, robust-ish), wells with s>0 (zero wells are annotation freaks)
import numpy.linalg as la
d = v[v.s > 0].copy()
X = np.column_stack([np.ones(len(d)), np.log1p(d.fam_n), np.log1p(d.fam_test)] + [(d["mode"] == m).astype(float) for m in ["bw", "pal", "rgba"]])
beta, *_ = la.lstsq(X, d.s.values, rcond=None)
res = d.s.values - X @ beta; s2 = res @ res / (len(d) - X.shape[1]); se = np.sqrt(np.diag(s2 * la.inv(X.T @ X)))
print("OLS s ~ 1 + log1p(fam_n) + log1p(fam_test) + mode (zero wells excluded):", {k: f"{b:+.4f} +- {e:.4f}" for k, b, e in zip(["c", "log1p_fam", "log1p_testsib", "bw", "pal", "rgba"], beta, se)})
print("test wells: fam_test (other test wells of the same W, mode) for unfamiliar wells:",
      t[t.fam_n < 20].fam_test.describe().round(1).to_dict(), "| b12 unfamiliar:", v[v.fam_n < 20].fam_test.describe().round(1).to_dict())

# ---------------- C ----------------
print("\n== C. sampling noise of the board ==")
# per-well SD of the score on the test composition (weighted SD of b12 wells with test weights)
mu = (v.w_test * v.s).sum(); sd = np.sqrt((v.w_test * (v.s - mu) ** 2).sum())
print(f"test-weighted per-well SD of s: {sd:.4f}")
print(f"  SE(public-300 mean - full-1000 mean) = {sd * np.sqrt(1/300 - 1/1000):.4f} | SE(public - private-700) = {sd * np.sqrt(1/300 + 1/700):.4f}")
d10 = pd.read_parquet("/workspace/scratch/dec/d10_base_0.35.parquet").s.reindex(v.index)
dd = v.s - d10
print(f"d10 official per-well mean {d10.mean():.4f} (file d10_base_0.35) | fused {v.s.mean():.4f} | paired diff mean {dd.mean() * 100:+.3f} pts, SD {dd.std():.4f}")
mu_d = (v.w_test * dd).sum(); sd_d = np.sqrt((v.w_test * (dd - mu_d) ** 2).sum())
print(f"  test-weighted paired diff {mu_d * 100:+.3f} pts, per-well SD {sd_d:.4f} -> SE of a paired board difference over 300 wells {sd_d / np.sqrt(300) * 100:.3f} pts"
      f" | public-vs-private flip SE {sd_d * np.sqrt(1/300 + 1/700) * 100:.3f} pts")
# simulate: draw 300 test-like wells (bootstrap from b12 with test weights) -> distribution of public score
rng = np.random.default_rng(1)
p = (v.w_test / v.w_test.sum()).values
sims = np.array([v.s.values[rng.choice(len(v), 300, p=p)].mean() for _ in range(20000)])
print(f"  simulated public-300 score from b12 (test-weighted resampling): mean {sims.mean():.4f}, sd {sims.std():.4f}, 5-95% [{np.quantile(sims, .05):.4f}, {np.quantile(sims, .95):.4f}]")
simd = np.array([dd.values[rng.choice(len(v), 300, p=p)].mean() for _ in range(20000)])
print(f"  simulated public-300 paired gain fused - d10: mean {simd.mean() * 100:+.3f}, sd {simd.std() * 100:.3f} pts, P(<=0) {(simd <= 0).mean():.3f}")

# ---------------- D ----------------
print("\n== D. robust test estimates ==")
# empirical Bayes: cell mean shrunk toward mode mean with prior strength k wells
def eb(vv, k):
    est = 0.0
    for (mo, fb), n_te in t.groupby(["mode", "fam"], observed=True).size().items():
        mode_mu = vv[vv["mode"] == mo].s.mean() if (vv["mode"] == mo).any() else vv[vv.fam == fb].s.mean()
        c = vv[(vv["mode"] == mo) & (vv.fam == fb)].s
        mu_c = (c.sum() + k * mode_mu) / (len(c) + k)
        est += n_te / len(t) * mu_c
    return est
for k in (0, 2, 5, 10, 20, 1e9):
    print(f"  EB shrinkage k={k:g}: {eb(v, k):.4f}")
# leave-one-out influence of each well on the mode x fam estimate
base = (v.w_test * v.s).sum()
infl = {}
for i in v.index:
    vv = v.drop(i)
    cell = (vv["mode"] == v.loc[i, "mode"]) & (vv.fam == v.loc[i, "fam"])
    infl[i] = None
# simpler: influence = w_test_i * (s_i - cell mean without i) approximately
cm = v.groupby(["mode", "fam"], observed=True).s.transform("sum"); cn = v.groupby(["mode", "fam"], observed=True).s.transform("size")
loo_mean = (cm - v.s) / (cn - 1).replace(0, np.nan)
v["influence_pts"] = (v.w_test * (v.s - loo_mean)) * 100
print("  wells whose removal moves the test estimate most (pts):")
print(v.sort_values("influence_pts")[["mode", "fam", "cell_n", "s", "w_test", "influence_pts"]].head(8).round(4).to_string())
# misregistered / annotation-freak wells known from the research log (irreducible for any method)
freak = ["fc78d0f2", "fee92755", "fb4c2baf", "fab67445"]
vv = v.drop(freak)
w2 = v.w_test.copy()
# recompute cell weights without the freak wells
_w = pd.Series(0.0, index=vv.index)
unf = lambda f: f in ("0", "1-4", "5-19")
for (mo, fb), n_te in t.groupby(["mode", "fam"], observed=True).size().items():
    idx = vv.index[(vv["mode"] == mo) & (vv.fam == fb)]
    if len(idx) == 0: idx = vv.index[(vv["mode"] == mo) & (vv.fam.map(unf) == unf(fb))]
    if len(idx) == 0: idx = vv.index[vv.fam == fb]
    _w[idx] += n_te / len(t) / len(idx)
print(f"  without the 4 misregistered wells (fc78d0f2 -26px, fee92755 rot180, fb4c2baf, fab67445 page drift): mode x fam {(_w * vv.s).sum():.4f}"
      f" | mode-only {reweight_mode(vv.s, vv['mode']):.4f} | plain {vv.s.mean():.4f}")
print(f"  the 4 wells cost (mode x fam scale): {((_w * vv.s).sum() - base) * 100:.2f} pts; (mode scale): {(reweight_mode(vv.s, vv['mode']) - reweight_mode(v.s, v['mode'])) * 100:.2f} pts")

# ---------------- E ----------------
print("\n== E. official per-well fused (sub 15) vs d10 on each scale ==")
for nm, ww in (("plain", pd.Series(1 / len(v), index=v.index)), ("test mode x fam", v.w_test)):
    print(f"  {nm}: d10 {(ww * d10).sum():.4f} fused {(ww * v.s).sum():.4f} gain {((ww * dd).sum()) * 100:+.3f} pts")
v["fam2"] = np.where(v.fam_n < 20, "unfam", "fam")
print(v.assign(dd=dd * 100).groupby(["mode", "fam2"]).dd.agg(["size", "mean", "std"]).round(3).to_string())
v.to_parquet(f"{OUT}/perwell_b12_full2.parquet")
