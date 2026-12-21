"""L7 / M5: unlabeled estimate of keep/drop decision errors per well on TEST vs b12, by stratum, from the calibrated fused
score f (M1 showed f is calibrated per stratum on b12). Expected wrong decisions per candidate at tau 0.35:
f if f < 0.35 (dropped, annotated with prob f) else 1 - f (kept, spurious with prob 1-f). All rows (zone unknown on test).
Also: how much of the test's expected error mass sits in wells/strata that b12 under-represents."""
import numpy as np, pandas as pd
V = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "ya", "f", "counted", "paired"])
T = pd.read_parquet("/workspace/scratch/diag/shared/best_test_table.parquet", columns=["id", "ya", "f_raw"]).rename(columns={"f_raw": "f"})
tags = pd.read_parquet("/workspace/scratch/tiff/tags.parquet"); tags["id"] = tags["id"].astype(str)
man = pd.read_csv("/workspace/rogii/data/train_manifest.csv", dtype={"id": str}); part = dict(zip(man.id, man.part))
tags["part"] = tags.id.map(part).fillna("test"); mm = {"RGB": "rgb", "RGBA": "rgba", "1": "bw", "L": "gray", "P": "pal"}
tags["m"] = tags["mode"].map(mm); tr = tags[tags.part.isin([f"b{i:02d}" for i in range(1, 12)])]; cnt = tr.groupby(["W", "m"]).size()
info = tags.set_index("id")
def prep(D):
    D["id"] = D["id"].astype(str); D["m"] = D.id.map(info.m)
    D["fam"] = np.where([cnt.get((info.at[i, 'W'], info.at[i, 'm']), 0) >= 20 for i in D.id], "fam", "unf")
    D["err"] = np.where(D.f < .35, D.f, 1 - D.f); D["unc"] = ((D.f >= .2) & (D.f < .6)).astype(float)
    W = D.groupby("id").agg(m=("m", "first"), fam=("fam", "first"), err=("err", "sum"), nwin=("ya", "nunique"), unc=("unc", "sum"))
    W["err_per_win"] = W.err / W.nwin; return W
Wv, Wt = prep(V), prep(T)
# check on b12: expected errors (unlabeled) vs realised errors on counted rows
L = V[(V.counted == 1) & V.paired.notna()].copy(); L["wrong"] = ((L.f >= .35) != (L.paired == 1)).astype(float)
L["experr"] = np.where(L.f < .35, L.f, 1 - L.f)
print("b12 counted rows: realised wrong decisions %.0f vs expected from f %.0f (calibration of the error count)" % (L.wrong.sum(), L.experr.sum()))
g = pd.concat({"b12": Wv.groupby(["m", "fam"]).agg(wells=("err", "size"), err_per_win=("err_per_win", "mean"), unc_per_well=("unc", "mean")),
               "test": Wt.groupby(["m", "fam"]).agg(wells=("err", "size"), err_per_win=("err_per_win", "mean"), unc_per_well=("unc", "mean"))}, axis=1)
pd.set_option("display.width", 200); print(g.round(3).to_string())
P = {"bw": 0.192, "gray": 0.004, "pal": 0.184, "rgb": 0.569, "rgba": 0.051}
for nm, W in (("b12 plain", Wv), ("test", Wt)):
    print(f"{nm:10s}: mean expected wrong decisions per window {W.err_per_win.mean():.3f}; unfamiliar share of wells {(W.fam=='unf').mean():.3f}")
# b12 reweighted to the test MODE mix only (what the board calibration uses)
mw = Wv.m.map(lambda x: P.get(x, 0) / (Wv.m == x).mean()); print("b12 reweighted to test mode mix: %.3f" % float((Wv.err_per_win * mw).sum() / mw.sum()))
# b12 reweighted to the test MODE x FAMILIARITY mix
key_v = Wv.m + "_" + Wv.fam; key_t = Wt.m + "_" + Wt.fam; pt = key_t.value_counts(normalize=True); pv = key_v.value_counts(normalize=True)
w2 = key_v.map(lambda k: pt.get(k, 0) / pv[k]); print("b12 reweighted to test mode x familiarity mix: %.3f" % float((Wv.err_per_win * w2).sum() / w2.sum()))
# where the test's expected keep/drop error mass sits, by (mode, width) family, with b12 coverage of that family
Wt["W"] = [info.at[i, "W"] for i in Wt.index]; Wv["W"] = [info.at[i, "W"] for i in Wv.index]
fam_t = Wt.groupby(["m", "W"]).agg(test_wells=("err", "size"), test_err=("err", "sum"), test_err_per_win=("err_per_win", "mean"))
fam_v = Wv.groupby(["m", "W"]).agg(b12_wells=("err", "size"), b12_err_per_win=("err_per_win", "mean"))
F = fam_t.join(fam_v, how="left").fillna({"b12_wells": 0})
F["train_wells_b01_11"] = [cnt.get((w, m), 0) for m, w in F.index]
F["share_of_test_err"] = F.test_err / F.test_err.sum()
print("\nTop test families by expected keep/drop error mass:")
print(F.sort_values("test_err", ascending=False).head(15).round(3).to_string())
print("share of test expected-error mass in families with < 3 b12 wells: %.3f" % F[F.b12_wells < 3].share_of_test_err.sum())
