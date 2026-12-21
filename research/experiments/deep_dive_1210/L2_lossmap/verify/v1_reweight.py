"""VERIFY L2-F4/F5/F6: independent recomputation of the test-weighted estimate from raw tables (does not import common.py).
Familiarity = number of b01-b11 wells with the same (W, mode). Weight of a b12 well = sum over test cells it represents."""
import sys
import numpy as np, pandas as pd
from collections import Counter
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
pd.set_option("display.width", 250)
w = data.wells_table(); t = data.test_table()
print("parts:", w.part.value_counts().sort_index().to_dict())
print("test rows", len(t), "| test modes", t["mode"].value_counts(dropna=False).to_dict())
tr = w[w.part != "b12"]; v = w[w.part == "b12"].copy()
print("train wells (b01-b11)", len(tr), "| b12", len(v))
c = Counter(zip(tr.W, tr["mode"]))
v["fam_n"] = [c.get(k, 0) for k in zip(v.W, v["mode"])]; t["fam_n"] = [c.get(k, 0) for k in zip(t.W, t["mode"])]
E = [0, 1, 5, 20, 100, 10**9]; L = ["0", "1-4", "5-19", "20-99", "100+"]
v["fam"] = pd.cut(v.fam_n, E, right=False, labels=L).astype(str); t["fam"] = pd.cut(t.fam_n, E, right=False, labels=L).astype(str)
s = pd.read_parquet("/workspace/scratch/dec/best15_f_0.35.parquet").s
v = v.set_index("id"); v["s"] = s.reindex(v.index)
print("b12 wells with score:", v.s.notna().sum(), "| plain mean %.5f" % v.s.mean())
P = data.TEST_MODE_P
mm = v.groupby("mode").s.mean(); print("mode means", mm.round(4).to_dict(), "| n", v["mode"].value_counts().to_dict())
print("mode-only reweighted: %.5f (normalised over modes present)" % (sum(P[m] * mm[m] for m in mm.index) / sum(P[m] for m in mm.index)))
print("unfamiliar share test %.3f b12 %.3f" % ((t.fam_n < 20).mean(), (v.fam_n < 20).mean()))
# cell weights with the analyst's borrowing rule (cell -> same mode same fam2 -> fam bin across modes)
unf = lambda f: f in ("0", "1-4", "5-19")
wt = pd.Series(0.0, index=v.index); src = []
for (mo, fb), n in t.groupby(["mode", "fam"]).size().items():
    idx = v.index[(v["mode"] == mo) & (v.fam == fb)]; how = "cell"
    if len(idx) == 0: idx = v.index[(v["mode"] == mo) & (v.fam.map(unf) == unf(fb))]; how = "mode+fam2"
    if len(idx) == 0: idx = v.index[v.fam == fb]; how = "fam"
    wt[idx] += n / len(t) / len(idx); src.append((mo, fb, n, len(idx), how))
print("weights sum", round(wt.sum(), 9))
est = (wt * v.s).sum(); print("TEST mode x fam5 estimate: %.5f  (analyst 0.9027)" % est)
old = pd.read_parquet("/workspace/scratch/diag/L2_lossmap/w_test_fam5.parquet").w_test
print("max |my weight - analyst weight| = %.2e" % (wt - old.reindex(wt.index)).abs().max())
v["w"] = wt; v["tl"] = wt * (1 - v.s) * 100
tot = v.tl.sum(); print("test-weighted loss pts %.3f" % tot)
srt = v.tl.sort_values(ascending=False)
print("top-10 share %.3f top-30 share %.3f | plain-loss share of same top-30 %.3f" % (srt.head(10).sum() / tot, srt.head(30).sum() / tot,
      (1 - v.s[srt.head(30).index]).sum() / (1 - v.s).sum()))
z = v[v.s < 1e-9]; print("zero-score wells:", len(z), list(z.index), "| test-pts %.3f share %.3f | plain pts %.3f" % (z.tl.sum(), z.tl.sum() / tot, (1 - z.s).sum() / len(v) * 100))
# thin cells
cn = v.groupby(["mode", "fam"]).size()
v["thin"] = [cn[(a, b)] < 10 for a, b in zip(v["mode"], v.fam)]
print("thin cells (<10 b12 wells): %d cells, %d wells, test share %.3f, loss pts %.3f (%.1f%%)" % (int((cn < 10).sum()), int(v.thin.sum()), v.w[v.thin].sum(), v.tl[v.thin].sum(), 100 * v.tl[v.thin].sum() / tot))
print(cn.to_string())
print("top-12 wells by test-weighted loss:"); print(v.loc[srt.head(12).index, ["mode", "fam", "fam_n", "W", "s", "w", "tl"]].round(4).to_string())
# leave-one-out influence on the estimate (recompute weights within the cell without the well)
infl = {}
for i in srt.head(8).index:
    vv = v.drop(index=i); ww = pd.Series(0.0, index=vv.index)
    for (mo, fb), n in t.groupby(["mode", "fam"]).size().items():
        idx = vv.index[(vv["mode"] == mo) & (vv.fam == fb)]
        if len(idx) == 0: idx = vv.index[(vv["mode"] == mo) & (vv.fam.map(unf) == unf(fb))]
        if len(idx) == 0: idx = vv.index[vv.fam == fb]
        ww[idx] += n / len(t) / len(idx)
    infl[i] = (est - (ww * vv.s).sum()) * 100
print("LOO influence on the estimate (pts; negative = the well pulls the estimate down):", {k: round(x, 2) for k, x in infl.items()})
v[["mode", "fam", "fam_n", "W", "s", "w", "tl"]].to_parquet("/workspace/scratch/diag/L2_lossmap/verify/v1_wells.parquet")
