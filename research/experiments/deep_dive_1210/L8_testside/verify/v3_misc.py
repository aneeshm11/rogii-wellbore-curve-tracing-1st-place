"""VERIFY L8-2 / L8-5 / L8-6 / L8-7 / L8-8 / L8-9 / L8-10 (light job).
L8-2: family / b12-coverage counts from scratch.  L8-5: agreement files - how many wells actually differ, concentration,
Spearman with predicted loss.  L8-6: family-mean count ratio vs true ratio + a multimodal-aware variant (distance of
our kept count to the NEAREST common annotated count of the family).  L8-7: rgb_1650 residual with / without the single
zero-ish well and against the selection of the worst of 15 families (random-effects shrinkage).  L8-8: empty windows
without the 3 near-empty wells.  L8-9: worst-5 % loss shares, board-noise SDs, z of the leader's lead.  L8-10: member spread."""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr, norm
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
pd.set_option("display.width", 220)
A = "/workspace/scratch/diag/L8_testside"; S = "/workspace/scratch/diag/shared"; D = "/workspace/scratch/dec"
pv = pd.read_parquet(f"{A}/val_wells_pred.parquet"); pt = pd.read_parquet(f"{A}/test_wells_pred.parquet")
wt = data.wells_table(); tr = wt[wt.part != "b12"]

# ---------------- L8-2 counts
tk = pt["mode"] + "_" + pt.W.astype(int).astype(str); vk = pv["mode"] + "_" + pv.W.astype(int).astype(str)
trk = set(tr["mode"] + "_" + tr.W.astype(int).astype(str))
nob12 = ~tk.isin(set(vk)); notr = ~tk.isin(trk)
loss = 1 - pt.pred
print(f"L8-2: test wells in families without any b12 well {int(nob12.sum())} ({loss[nob12].sum() / 10:.2f} pt of {loss.sum() / 10:.2f}); without any training well {int(notr.sum())} ({loss[notr].sum() / 10:.2f} pt)")
scan = pt["mode"].isin(["bw", "pal", "gray"]); unf = pt.fam < 20
print(f"L8-2: scanned {int(scan.sum())} wells {loss[scan].sum() / 10:.2f} pt | unfamiliar {int(unf.sum())} {loss[unf].sum() / 10:.2f} pt | scanned-unfamiliar {int((scan & unf).sum())} {loss[scan & unf].sum() / 10:.2f} pt "
      f"| b12 scanned-unfamiliar {int((pv['mode'].isin(['bw', 'pal']) & (pv.fam < 20)).sum())}")

# ---------------- L8-5 agreement
for nm in ("agree_14_15", "agree_11_12"):
    a = pd.read_parquet(f"/workspace/scratch/geo/{nm}.parquet"); a["dis"] = 1 - a.agree
    j = a.join(pt[["pred"]])
    ds = j.dis.sort_values(ascending=False); cum = ds.cumsum() / ds.sum()
    print(f"L8-5 {nm}: wells with agree < 0.999: {int((j.agree < 0.999).sum())}, < 0.99: {int((j.agree < 0.99).sum())}, < 0.95: {int((j.agree < 0.95).sum())}, < 0.9: {int((j.agree < 0.9).sum())} "
          f"| top-50 / 100 / 200 wells hold {cum.iloc[49]:.1%} / {cum.iloc[99]:.1%} / {cum.iloc[199]:.1%} of the disagreement "
          f"| spearman(dis, pred loss) {spearmanr(j.dis, 1 - j.pred).correlation:.3f} | mean dis {j.dis.mean():.4f}")

# ---------------- L8-9 worst-well shares on b12 and noise
s = pv.s; l = 1 - s; n5 = int(round(0.05 * len(pv)))
w_act = l.sort_values(ascending=False); w_pred = pv.pred_oof.sort_values()
print(f"L8-9: b12 loss {l.sum() / len(pv) * 100:.2f} pt; actual-worst {n5} wells hold {w_act.head(n5).sum() / l.sum():.1%}; predicted-worst {n5} hold {l[w_pred.index[:n5]].sum() / l.sum():.1%}; "
      f"overlap of the two sets {len(set(w_act.index[:n5]) & set(w_pred.index[:n5]))}")
def L(t):
    return pd.read_parquet(f"{D}/{t}_0.35.parquet").s
for a_, b_ in [("single_c03", "single_e01"), ("best15_f", "single_e01"), ("ctrl_s20s_d10r53f_sA", "ctrl_s20s_d10r53f_sB"), ("bag_s0", "bag_sbag")]:
    x = L(a_); y = L(b_); dd = (x - y).dropna(); sd = dd.std()
    print(f"L8-9: {a_} - {b_}: n {len(dd)} sd/well {sd:.4f} -> SD pub-full {sd * np.sqrt(1 / 300 - 1 / 1000) * 100:.2f} pt, SD pub-priv {sd * np.sqrt(1 / 300 + 1 / 700) * 100:.2f} pt")
for sd_w in (0.052, 0.060, 0.080):
    spf = sd_w * np.sqrt(1 / 300 - 1 / 1000) * 100; spp = sd_w * np.sqrt(1 / 300 + 1 / 700) * 100
    for lead, nm in ((0.55, "1st"), (0.26, "2nd")):
        for sel in (0.0, 0.10):
            print(f"L8-9: per-well sd {sd_w:.3f}: lead of {nm} {lead:.2f} pt, selection {sel:.2f}: z vs pub-full noise {(lead - sel) / spf:.2f}, "
                  f"z vs pub-priv {(lead - sel) / spp:.2f}, P(we beat them on private | flat prior) {norm.cdf(-(lead - sel) / spp):.2f}")
rng = np.random.default_rng(0)
print("L8-9: E[max of N iid N(0,1)]: " + " ".join(f"N={N}: {rng.standard_normal((200000, N)).max(1).mean():.3f}" for N in (16, 66)))

# ---------------- L8-6 family-count ratio vs true ratio + multimodal variant
ann = pd.read_parquet(f"{A}/ann_pw_all.parquet"); atr = ann[ann.part != "b12"].dropna(subset=["ann_pw"])
fam_counts = {k: g.ann_pw.round().astype(int).value_counts(normalize=True) for k, g in atr.groupby(["W", "mode"])}
fam_mean = atr.groupby(["W", "mode"]).ann_pw.mean(); fam_n = atr.groupby(["W", "mode"]).size()
v = pv.copy(); keys = list(zip(v.W.astype(int), v["mode"]))
v["n_tr"] = [fam_n.get(k, 0) for k in keys]; v["ann_fam"] = [fam_mean.get(k, np.nan) for k in keys]
v = v[(v.n_tr >= 3) & v.lab_ann_pw.notna() & (v.kin_pw > 0)].copy()
v["lr_fam"] = np.log(v.kin_pw / v.ann_fam); v["lr_true"] = np.log(v.kin_pw / v.lab_ann_pw)
def nearest_common(row, k):
    vc = fam_counts[k]; common = vc[vc >= 0.10].index.values
    return np.min(np.abs(np.log(row.kin_pw / np.maximum(common, 0.5)))) if len(common) else np.nan
v["lr_near"] = [nearest_common(r, k) for r, k in zip(v.itertuples(), zip(v.W.astype(int), v["mode"]))]
v["bad"] = (np.abs(v.lr_true) > np.log(1.5)).astype(int)
print(f"L8-6: {len(v)} b12 wells; corr(lr_fam, lr_true) {np.corrcoef(v.lr_fam, v.lr_true)[0, 1]:.3f}; corr(|lr_fam|, |lr_true|) {np.corrcoef(np.abs(v.lr_fam), np.abs(v.lr_true))[0, 1]:.3f}; "
      f"spearman(|lr_fam|, s) {spearmanr(np.abs(v.lr_fam), v.s).correlation:.3f}")
from sklearn.metrics import roc_auc_score
print(f"L8-6 multimodal: distance to the nearest common (>= 10 % of training wells) family count: AUC for |true ratio| > 1.5 {roc_auc_score(v.bad, v.lr_near):.3f} "
      f"(|family-mean ratio| AUC {roc_auc_score(v.bad, np.abs(v.lr_fam)):.3f}); spearman(lr_near, s) {spearmanr(v.lr_near, v.s).correlation:.3f}; "
      f"wells with lr_near > log 1.3: {int((v.lr_near > np.log(1.3)).sum())} score {v[v.lr_near > np.log(1.3)].s.mean():.3f} vs {v[v.lr_near <= np.log(1.3)].s.mean():.3f}")

# ---------------- L8-7 rgb_1650
pv["res"] = pv.s - pv.pred_oof
f = pv[vk == "rgb_1650"]
print(f"L8-7: rgb_1650 b12 {len(f)} wells: mean residual {f.res.mean():+.4f} (se {f.res.std() / np.sqrt(len(f)):.4f}); without fab67445 {f.drop('fab67445').res.mean():+.4f} "
      f"(se {f.drop('fab67445').res.std() / np.sqrt(len(f) - 1):.4f}); fab67445 s {f.loc['fab67445', 's']:.3f} pred {f.loc['fab67445', 'pred_oof']:.3f}; median residual {f.res.median():+.4f}")
fams = pv.groupby(vk).res.agg(["size", "mean", "std"]); fams = fams[fams["size"] >= 5]; fams["se"] = fams["std"] / np.sqrt(fams["size"])
z = fams["mean"] / fams.se
print(f"L8-7: {len(fams)} b12 families with >= 5 wells; z of rgb_1650 {z.get('rgb_1650'):.2f}; min z {z.min():.2f} ({z.idxmin()}); E[min of {len(fams)} N(0,1)] "
      f"{-rng.standard_normal((200000, len(fams))).max(1).mean():.2f}")
# random-effects (method of moments) shrinkage of the family residual
tau2 = max(0.0, fams["mean"].var() - (fams.se ** 2).mean())
shr = tau2 / (tau2 + fams.se ** 2)
print(f"L8-7: between-family residual variance tau^2 {tau2:.6f} (tau {np.sqrt(tau2):.4f}); shrunk rgb_1650 residual {shr['rgb_1650'] * fams.loc['rgb_1650', 'mean']:+.4f} "
      f"-> hidden test loss {shr['rgb_1650'] * fams.loc['rgb_1650', 'mean'] * 73 / 10:+.3f} pt (analyst {fams.loc['rgb_1650', 'mean'] * 73 / 10:+.3f})")
g3 = f[f.lab_ann_pw.round() == 3]
print(f"L8-7: rgb_1650 3-curve wells {len(g3)}: s {g3.s.mean():.3f}, kin_pw {g3.kin_pw.mean():.2f}; their loss {(1 - g3.s).sum() / len(pv) * 100:.2f} pt of b12 mean; "
      f"fab67445 alone {(1 - f.loc['fab67445', 's']) / len(pv) * 100:.2f} pt")

# ---------------- L8-8 empty windows
t = pd.read_parquet(f"{S}/best_test_table.parquet", columns=["id", "ya", "f_raw"])
vv = pd.read_parquet(f"{S}/best_val_table.parquet", columns=["id", "ya", "f"])
et = t.groupby(["id", "ya"]).f_raw.max().lt(0.35).groupby(level=0).mean(); ev = vv.groupby(["id", "ya"]).f.max().lt(0.35).groupby(level=0).mean()
three = ["df57fb8a", "14afc824", "563c8dc2"]
print(f"L8-8: mean empty-window share test {et.mean():.4f} vs b12 {ev.mean():.4f} (ratio {et.mean() / ev.mean():.1f}); test without the 3 near-empty wells {et.drop(three).mean():.4f} "
      f"(ratio {et.drop(three).mean() / ev.mean():.1f}); wells with >= 1 empty window: test {(et > 0).mean():.3f} b12 {(ev > 0).mean():.3f}; pooled windows: test "
      f"{t.groupby(['id', 'ya']).f_raw.max().lt(0.35).mean():.4f} b12 {vv.groupby(['id', 'ya']).f.max().lt(0.35).mean():.4f}")

# ---------------- L8-10 member spread
for nm, fn, fc in (("b12", f"{S}/best_val_table.parquet", "f"), ("test", f"{S}/best_test_table.parquet", "f_raw")):
    d = pd.read_parquet(fn, columns=["f", "p0", "p1", "p2", "p3", "p4"] + (["f_raw"] if fc == "f_raw" else []))
    P = d[["p0", "p1", "p2", "p3", "p4"]].values; sd = P.std(1); ff = d[fc].values
    for lo, hi in ((0.2, 0.6), (0.35, 0.95)):
        m = (ff >= lo) & (ff < hi)
        print(f"L8-10: {nm} f in [{lo}, {hi}): n {int(m.sum())} mean member std {sd[m].mean():.4f}")
