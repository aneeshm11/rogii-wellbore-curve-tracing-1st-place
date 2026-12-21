"""L7 / M1: calibration and prior shift (Saerens-Latinne-Decaestecker 2002 EM) of the fused keep/drop score f,
held-out b12 (labels) vs the 1,000 test wells (no labels). Light CPU script (pandas only).
Strata: scan mode x template familiarity (# b01-b11 training wells with the same width and mode, >=20 = familiar).
Question: does the TEST set carry a different prior of 'annotated' among candidates than b12 in the same stratum
(=> the 0.35 threshold tuned on b12 would be off on test), and is f calibrated on b12 per stratum?"""
import os, sys, numpy as np, pandas as pd
os.environ.setdefault("TMPDIR", "/workspace/scratch")
V = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet")
T = pd.read_parquet("/workspace/scratch/diag/shared/best_test_table.parquet")
tags = pd.read_parquet("/workspace/scratch/tiff/tags.parquet")
man = pd.read_csv("/workspace/rogii/data/train_manifest.csv", dtype={"id": str})
tags["id"] = tags["id"].astype(str)
part = dict(zip(man["id"], man["part"]))
tags["part"] = tags["id"].map(part).fillna("test")
mm = {"RGB": "rgb", "RGBA": "rgba", "1": "bw", "L": "gray", "P": "pal"}
tags["m"] = tags["mode"].map(mm).fillna(tags["mode"])
tr = tags[tags.part.isin([f"b{i:02d}" for i in range(1, 12)])]
cnt = tr.groupby(["W", "m"]).size()
tags["famn"] = [cnt.get((w, m), 0) for w, m in zip(tags.W, tags.m)]
info = tags.set_index("id")[["m", "famn", "part"]]
for D in (V, T):
    D["id"] = D["id"].astype(str)
    D["m"] = D["id"].map(info["m"]); D["famn"] = D["id"].map(info["famn"])
    D["fam"] = np.where(D["famn"] >= 20, "fam", "unf")
T["fs"] = T["f_raw"] if "f_raw" in T.columns else T["f"]
V["fs"] = V["f"]
# well-level shares
wv = V.groupby("id").first(); wt = T.groupby("id").first()
print("wells b12:", len(wv), "unfamiliar share %.3f" % (wv.fam == "unf").mean(), "| test:", len(wt), "unfamiliar share %.3f" % (wt.fam == "unf").mean())

def em_prior(p, pi_tr, it=200):
    """Saerens et al. 2002: re-estimate the class prior on unlabeled data from calibrated posteriors p (trained at prior pi_tr)."""
    p = np.clip(p, 1e-6, 1 - 1e-6); pi = pi_tr
    for _ in range(it):
        a = (pi / pi_tr) * p; b = ((1 - pi) / (1 - pi_tr)) * (1 - p)
        q = a / (a + b); pi_new = q.mean()
        if abs(pi_new - pi) < 1e-7: break
        pi = pi_new
    return pi, q

# labelled universe on b12: counted rows (inside the true zone) with a paired label
L = V[(V.counted == 1) & V.paired.notna()].copy()
print("\n== b12 reliability of f (counted rows): bin -> n, mean f, paired rate")
bins = [0, .05, .15, .25, .35, .45, .55, .7, .85, .95, 1.01]
L["b"] = pd.cut(L.fs, bins, right=False)
print(L.groupby("b", observed=True).agg(n=("paired", "size"), f=("fs", "mean"), paired=("paired", "mean")).round(3).to_string())

print("\n== per stratum: b12 counted rows: n, mean f, paired rate (true prior), kept share; test (ALL rows, zone unknown) vs b12 ALL rows: mean f, kept share, EM prior")
rows = []
for (m, fa), g in V.groupby(["m", "fam"]):
    gl = g[(g.counted == 1) & g.paired.notna()]
    gt = T[(T.m == m) & (T.fam == fa)]
    if len(gl) < 50 or len(gt) < 50: continue
    pi_b12_all, _ = em_prior(g.fs.values, g.fs.mean())  # sanity: EM at its own mean returns ~mean
    pi_t, _ = em_prior(gt.fs.values, g.fs.mean())
    rows.append(dict(mode=m, fam=fa, wells_b12=g.id.nunique(), wells_test=gt.id.nunique(),
                     b12_cnt_n=len(gl), b12_cnt_meanf=gl.fs.mean(), b12_cnt_paired=gl.paired.mean(), b12_cnt_kept=(gl.fs >= .35).mean(),
                     b12_all_meanf=g.fs.mean(), b12_all_kept=(g.fs >= .35).mean(),
                     test_all_meanf=gt.fs.mean(), test_all_kept=(gt.fs >= .35).mean(), test_EMprior=pi_t,
                     b12_cand_per_win=g.groupby(["id", "ya"]).size().mean(), test_cand_per_win=gt.groupby(["id", "ya"]).size().mean()))
R = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))
# The decision-relevant quantity: share of candidates in the uncertain band
print("\n== share of candidates with 0.2 <= f < 0.6 (uncertain band), b12 all rows vs test all rows, per stratum")
for (m, fa), g in V.groupby(["m", "fam"]):
    gt = T[(T.m == m) & (T.fam == fa)]
    if len(g) < 50 or len(gt) < 50: continue
    u1 = ((g.fs >= .2) & (g.fs < .6)).mean(); u2 = ((gt.fs >= .2) & (gt.fs < .6)).mean()
    print(f"{m:5s} {fa}  b12 {u1:.3f}  test {u2:.3f}")
gu = ((V.fs >= .2) & (V.fs < .6)).mean(); tu = ((T.fs >= .2) & (T.fs < .6)).mean()
print(f"ALL        b12 {gu:.3f}  test {tu:.3f}")
