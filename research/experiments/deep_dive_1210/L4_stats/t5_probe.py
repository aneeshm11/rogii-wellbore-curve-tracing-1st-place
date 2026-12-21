"""L4 task 5: simulated systematic leaderboard probing on b12 (superpopulation bootstrap: a 300-well 'public' drawn with the
test mode mix from the 415 held-out wells; 'true' = what the same choice gives on the whole b12 population with test mode
weights = the expected PRIVATE effect). Per-well official scores of real variants of submission 15's pipeline (pw/*.parquet,
from t5_eval.py) and of other pipelines (dec/*.parquet).
 A) per-mode threshold tuned on public   B) per-mode member weights tuned on public   C) global threshold / weights
 D) aggressive not allowed 'group swap': wells split into G groups, one submission per group tells (to 4 decimals)
    whether pipeline B beats A on that group's PUBLIC wells; B is used where it looked better."""
import glob, os
import numpy as np, pandas as pd
from common import *
rng = np.random.default_rng(11)
PW = "/workspace/scratch/diag/L4_stats/pw/"
def lp(fn): return pd.read_parquet(fn).s.reindex(IDS).values
taus = [0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
VT = np.vstack([lp(f"{PW}w21111_t{t:.2f}.parquet") for t in taus]); i0 = taus.index(0.35)
wnames = sorted(os.path.basename(f)[:-14] for f in glob.glob(f"{PW}w*_t0.35.parquet"))
VW = np.vstack([lp(f"{PW}{w}_t0.35.parquet") for w in wnames]); j0 = wnames.index("w21111")
mode = B12.loc[IDS, "mode"].values
cnt = {"bw": 58, "pal": 55, "rgb": 172, "rgba": 15}     # test mix of 300 public wells (gray -> rgb)
idx = {m: np.where(mode == m)[0] for m in MODES}
def true_mode_means(V): return {m: V[:, idx[m]].mean(1) for m in MODES}
TT, TW = true_mode_means(VT), true_mode_means(VW)
def true_score(TM, choice):  # choice: dict mode -> variant index
    return sum(PM[m] * TM[m][choice[m]] for m in MODES)
print("true (b12, test-mode weighted) score per threshold:", {t: round(100 * true_score(TT, {m: k for m in MODES}), 2) for k, t in enumerate(taus)})
print("true per mode best threshold:", {m: taus[int(TT[m].argmax())] for m in MODES}, " oracle per-mode gain (pt):",
      round(100 * (true_score(TT, {m: int(TT[m].argmax()) for m in MODES}) - true_score(TT, {m: i0 for m in MODES})), 3))
print("weights:", wnames); print("true per weighting:", {w: round(100 * true_score(TW, {m: k for m in MODES}), 2) for k, w in enumerate(wnames)})
print("true per mode best weighting:", {m: wnames[int(TW[m].argmax())] for m in MODES}, " oracle per-mode gain (pt):",
      round(100 * (true_score(TW, {m: int(TW[m].argmax()) for m in MODES}) - true_score(TW, {m: j0 for m in MODES})), 3))

R = 20000
def probe(V, TM, base, per_mode=True):
    pg, tg = np.zeros(R), np.zeros(R)
    for r in range(R):
        pub = {m: rng.choice(idx[m], size=cnt[m], replace=True) for m in MODES}
        pm = {m: V[:, pub[m]].mean(1) for m in MODES}           # public mean per mode per variant
        if per_mode:
            ch = {m: int(np.argmax(pm[m])) for m in MODES}
        else:
            tot = sum(cnt[m] * pm[m] for m in MODES); k = int(np.argmax(tot)); ch = {m: k for m in MODES}
        pg[r] = sum(cnt[m] * (pm[m][ch[m]] - pm[m][base]) for m in MODES) / 300
        tg[r] = true_score(TM, ch) - true_score(TM, {m: base for m in MODES})
    return 100 * pg, 100 * tg
rows = []
for lab, V, TM, base in (("thresholds", VT, TT, i0), ("member weights", VW, TW, j0)):
    for pm_ in (False, True):
        pg, tg = probe(V, TM, base, pm_)
        nsub = (len(V) - 1) * (4 if pm_ else 1)
        rows.append(dict(knob=lab, per_mode=pm_, submissions=nsub, public_gain_pt=pg.mean(), public_gain_p90=np.percentile(pg, 90),
                         true_private_gain_pt=tg.mean(), P_private_worse=(tg < -1e-9).mean(), inflation_pt=pg.mean() - tg.mean()))
t = pd.DataFrame(rows); pd.set_option("display.width", 220)
print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}")); t.to_csv("t5_probe_knobs.csv", index=False)

# ---------------- D) group swap ----------------
print("\nD) group-swap probing (not allowed): A = submission 15; B = another pipeline; public 300 / private 700 drawn from b12 with test mix")
A = load("best15_f_0.35").values
cnt_t = {"bw": 193, "pal": 185, "rgb": 571, "rgba": 51}
rows = []
for labB, tagB in (("d10 single", "orcb_s2_0.35"), ("sub9 pair", "s2_0.35"), ("c01_r3", "single_c01_r3_0.35"), ("e01 ConvNeXt-B (independent)", "single_e01_0.35")):
    B = load(tagB).values; d = B - A
    true_d = sum(PM[m] * d[idx[m]].mean() for m in MODES)
    for G in (6, 16, 32, 64):
        res = []
        for r in range(3000):
            test = np.concatenate([rng.choice(idx[m], size=cnt_t[m], replace=True) for m in MODES]); rng.shuffle(test)
            ispub = np.zeros(1000, bool); ispub[:300] = True
            grp = rng.integers(0, G, size=1000)
            sA = A[test[ispub]].mean()
            dpub = np.bincount(grp[:300], weights=d[test[:300]], minlength=G) / 300
            dprv = np.bincount(grp[300:], weights=d[test[300:]], minlength=G) / 700
            shown = np.round(sA + dpub, 4) - np.round(sA, 4) > 0          # what the board shows (4 decimals)
            gain_pub = dpub[shown].sum(); gain_prv = dprv[shown].sum()
            res.append((gain_pub, gain_prv))
        res = 100 * np.array(res)
        rows.append(dict(B=labB, true_B_minus_A_pt=100 * true_d, sd_well_pt=100 * mix_sd(pd.Series(d, index=IDS))[0], groups_eq_submissions=G,
                         public_gain_pt=res[:, 0].mean(), private_gain_pt=res[:, 1].mean(), P_private_worse=(res[:, 1] < 0).mean()))
t = pd.DataFrame(rows)
print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}")); t.to_csv("t5_probe_swap.csv", index=False)
