"""L8: stratified doubly-robust estimate of the TEST mean of submission 15: per cell (mode x familiarity group) the mean
predicted test score + the mean OUT-OF-FOLD residual (actual - predicted) of the b12 wells of that cell (shrunk towards
the global residual when the cell is small); bootstrap over b12 wells for an SE.  Also: public-board subset noise.
Light job: python dr_cells.py"""
import numpy as np, pandas as pd
OUT = "/workspace/scratch/diag/L8_testside"
pv = pd.read_parquet(f"{OUT}/val_wells_pred.parquet"); pt = pd.read_parquet(f"{OUT}/test_wells_pred.parquet")
pv["res"] = pv.s - pv.pred_oof
for d in (pv, pt):
    d["scan"] = d["mode"].isin(["bw", "pal", "gray"])
    d["grp"] = np.where(d.fam < 20, "unf", "fam")
    d["cell"] = np.where(d.scan, "scan", np.where(d["mode"] == "rgba", "rgba", "rgb")) + "_" + d.grp
    d["cell2"] = d["mode"].replace({"gray": "bw"}) + "_" + d.grp
pd.set_option("display.width", 200)


def est(pv, pt, cell, k_shrink=0.0):
    g = pv.res.mean(); out = 0.0; rows = []
    for c, tg in pt.groupby(cell):
        vb = pv[pv[cell] == c]; n = len(vb)
        r = (vb.res.sum() + k_shrink * g) / (n + k_shrink) if n + k_shrink > 0 else g
        out += len(tg) * (tg.pred.mean() + r); rows.append((c, len(tg), n, tg.pred.mean(), vb.res.mean() if n else np.nan, r, tg.pred.mean() + r))
    return out / len(pt), pd.DataFrame(rows, columns=["cell", "n_test", "n_b12", "pred_test", "res_b12_raw", "res_used", "corrected"]).set_index("cell")


rng = np.random.default_rng(1)
for cell in ("cell", "cell2"):
    for k in (0.0, 10.0):
        m, tab = est(pv, pt, cell, k)
        bs = []
        for b in range(1000):
            ix = np.concatenate([rng.choice(np.flatnonzero(pv[cell].values == c), (pv[cell] == c).sum()) for c in pv[cell].unique()])
            bs.append(est(pv.iloc[ix], pt, cell, k)[0])
        print(f"[{cell}, shrink k={k:.0f}] stratified DR estimate of the TEST mean: {m:.4f} (bootstrap SE over b12 wells {np.std(bs):.4f}); plain regression {pt.pred.mean():.4f}")
        if k == 10.0:
            print(tab.round(4).to_string())
# residual by cell with SE
r = pv.groupby("cell2").res.agg(["size", "mean", "std"]); r["se"] = r["std"] / np.sqrt(r["size"])
print("\nOOF residual (actual - predicted) of b12 wells by mode x familiarity:"); print(r.round(4).to_string())
# how far can a random 300-well public subset sit from the full-test mean (finite population)?
sd = np.sqrt(pv.s.var())
for nm, s_ in (("b12 per-well sd", sd), ("test predicted sd (+ residual var)", np.sqrt(pt.pred.var() + pv.res.var()))):
    se = s_ * np.sqrt((1 / 300 - 1 / 1000)) ; sed = s_ * np.sqrt(1 / 300 + 1 / 700)
    print(f"{nm} {s_:.4f}: SE of the public (300) mean around the full-test mean {se:.4f}; SD of public - private (700) {sed:.4f}")
