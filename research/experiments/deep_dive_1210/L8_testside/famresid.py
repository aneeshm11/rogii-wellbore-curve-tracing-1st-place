"""L8: unlabelled statistics of b12 vs test by (mode x familiarity) cell; b12 families (>= 5 wells): out-of-fold residual
of the per-well predictor and the implied hidden test loss. Light job."""
import numpy as np, pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 100)
OUT = "/workspace/scratch/diag/L8_testside"
pv = pd.read_parquet(f"{OUT}/val_wells_pred.parquet"); pt = pd.read_parquet(f"{OUT}/test_wells_pred.parquet")
pv["res"] = pv.s - pv.pred_oof
for d in (pv, pt):
    d["cell"] = d["mode"].replace({"gray": "bw"}) + "_" + np.where(d.fam < 20, "unf", "fam")
cols = ["clean_share", "unc_share", "exp_err_pw", "ek_pw", "ed_pw", "kf_mean", "pstd_mean", "cand_pw", "kin_pw", "frag_k_sh", "cnt_dev", "lfam"]
a = pv.groupby("cell")[cols + ["s", "pred_oof"]].mean(); a["n"] = pv.groupby("cell").size()
b = pt.groupby("cell")[cols + ["pred"]].mean(); b["n"] = pt.groupby("cell").size()
print("b12 cells (unlabelled stats + actual s):"); print(a.round(3).to_string())
print("test cells (unlabelled stats + predicted):"); print(b.round(3).to_string())
f = pv.groupby("fam_key").agg(n=("s", "size"), s=("s", "mean"), med=("s", "median"), pred=("pred_oof", "mean"), res=("res", "mean"), nzero=("s", lambda x: int((x < 0.3).sum())))
f["se"] = pv.groupby("fam_key").res.std() / np.sqrt(f.n)
nt = pt.groupby("fam_key").size(); f["n_test"] = nt.reindex(f.index).fillna(0).astype(int)
f["hidden_pts"] = f.res * f.n_test / 10.0
print("\nb12 families with >= 5 wells: OOF residual (actual - predicted) and implied hidden test loss (res x n_test / 1000, in points):")
print(f[f.n >= 5].sort_values("hidden_pts").round(3).to_string())
