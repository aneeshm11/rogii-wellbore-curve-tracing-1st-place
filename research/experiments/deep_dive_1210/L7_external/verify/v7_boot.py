"""Well-level bootstrap of the b12 side of two L7-F4 comparisons: (i) expected wrong decisions per window, b12 reweighted to
the test mode x familiarity mix (analyst 0.404 vs test 0.433); (ii) uncertain-band share in bw-unfamiliar (10 wells) and
palette-familiar (12 wells) strata (analyst: test twice b12)."""
import numpy as np, pandas as pd
V = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "ya", "f"])
T = pd.read_parquet("/workspace/scratch/diag/shared/best_test_table.parquet", columns=["id", "ya", "f_raw"]).rename(columns={"f_raw": "f"})
tags = pd.read_parquet("/workspace/scratch/tiff/tags.parquet"); tags["id"] = tags.id.astype(str)
man = pd.read_csv("/workspace/rogii/data/train_manifest.csv", dtype={"id": str}); part = dict(zip(man.id, man.part))
tags["part"] = tags.id.map(part).fillna("test"); tags["m"] = tags["mode"].map({"RGB": "rgb", "RGBA": "rgba", "1": "bw", "L": "gray", "P": "pal"})
cnt = tags[tags.part.isin([f"b{i:02d}" for i in range(1, 12)])].groupby(["W", "m"]).size(); info = tags.set_index("id")
def prep(D):
    D["id"] = D.id.astype(str); D["err"] = np.where(D.f < .35, D.f, 1 - D.f); D["unc"] = ((D.f >= .2) & (D.f < .6)).astype(float)
    W = D.groupby("id").agg(err=("err", "sum"), nwin=("ya", "nunique"), unc=("unc", "sum"), n=("f", "size"))
    W["m"] = W.index.map(info.m); W["fam"] = np.where([cnt.get((info.at[i, "W"], info.at[i, "m"]), 0) >= 20 for i in W.index], "fam", "unf")
    W["key"] = W.m + "_" + W.fam; W["epw"] = W.err / W.nwin; return W
Wv, Wt = prep(V), prep(T)
pt = Wt.key.value_counts(normalize=True)
def rw(W):
    pv = W.key.value_counts(normalize=True); w = W.key.map(lambda k: pt.get(k, 0) / pv[k]); return float((W.epw * w).sum() / w.sum())
rng = np.random.default_rng(1); est = rw(Wv); bs = []
keys = Wv.groupby("key").indices
for _ in range(2000):
    idx = np.concatenate([rng.choice(v, len(v)) for v in keys.values()]); bs.append(rw(Wv.iloc[idx]))
bs = np.array(bs); tv = Wt.epw.mean()
print("(i) expected wrong decisions/window: test %.3f | b12 mode x fam reweighted %.3f, stratified bootstrap 95%% [%.3f, %.3f] | P(b12 >= test) %.3f" % (tv, est, *np.quantile(bs, [.025, .975]), (bs >= tv).mean()))
for k in ("bw_unf", "pal_fam", "pal_unf", "rgba_unf"):
    g = Wv[Wv.key == k]; gt = Wt[Wt.key == k]
    sh = lambda G: G.unc.sum() / G.n.sum()
    b = [sh(g.iloc[rng.integers(0, len(g), len(g))]) for _ in range(4000)]
    print(f"(ii) {k}: b12 {sh(g):.3f} ({len(g)} wells) 95% [{np.quantile(b,.025):.3f}, {np.quantile(b,.975):.3f}] | test {sh(gt):.3f} ({len(gt)} wells)")
