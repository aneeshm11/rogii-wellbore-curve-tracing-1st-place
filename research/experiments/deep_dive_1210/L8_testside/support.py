"""L8: does b12 cover the test set in the space of our own unlabelled per-well statistics?  Same-mode k-nearest b12
neighbours (standardised features): out-of-support share (distance to the 5th neighbour above the 95th percentile of the
b12 leave-one-out distances), kNN estimate of the test mean (10 neighbours).  Light job."""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
OUT = "/workspace/scratch/diag/L8_testside"
pd.set_option("display.width", 220)
sv = pd.read_parquet(f"{OUT}/val_wells_pred.parquet"); st = pd.read_parquet(f"{OUT}/test_wells_pred.parquet")
for d in (sv, st):
    d["lcand"] = np.log1p(d.cand_pw); d["m"] = d["mode"].replace({"gray": "bw"})
F = ["exp_err_pw", "ek_pw", "ed_pw", "clean_share", "kf_mean", "fmax_mean", "kept_qual_L", "frag_k_sh", "lcand", "kstd_mean", "cnt_dev", "lfam", "unc_share", "kin_pw"]
sc = StandardScaler().fit(pd.concat([sv[F], st[F]]).fillna(0)); Xv = sc.transform(sv[F].fillna(0)); Xt = sc.transform(st[F].fillna(0))
rows = []; knn_t = np.zeros(len(st)); d5_t = np.zeros(len(st)); d5_v = np.zeros(len(sv)); knn_v = np.zeros(len(sv))
for m in sv.m.unique():
    iv = np.flatnonzero(sv.m.values == m); it = np.flatnonzero(st.m.values == m)
    Dvv = np.sqrt(((Xv[iv][:, None] - Xv[iv][None]) ** 2).sum(-1)); np.fill_diagonal(Dvv, np.inf)
    o = np.sort(Dvv, 1); d5_v[iv] = o[:, min(4, o.shape[1] - 1)]
    knn_v[iv] = np.array([sv.s.values[iv][np.argsort(Dvv[i])[:10]].mean() for i in range(len(iv))])
    Dtv = np.sqrt(((Xt[it][:, None] - Xv[iv][None]) ** 2).sum(-1)); o = np.sort(Dtv, 1)
    d5_t[it] = o[:, min(4, o.shape[1] - 1)]
    knn_t[it] = np.array([sv.s.values[iv][np.argsort(Dtv[i])[:10]].mean() for i in range(len(it))])
    thr = np.quantile(d5_v[iv], 0.95)
    rows.append((m, len(iv), len(it), np.median(d5_v[iv]), np.median(d5_t[it]), (d5_t[it] > thr).mean(), (1 - st.pred.values[it][d5_t[it] > thr]).sum() / 10.0))
r = pd.DataFrame(rows, columns=["mode", "n_b12", "n_test", "b12_LOO_d5_med", "test_d5_med", "test_out_of_support", "pred_loss_pts_out"]).set_index("mode")
print(r.round(3).to_string())
print(f"kNN (10 same-mode b12 neighbours) estimate: test mean {knn_t.mean():.4f} | b12 LOO kNN mean {knn_v.mean():.4f} (actual {sv.s.mean():.4f}); "
      f"kNN R2 on b12 {1 - np.mean((knn_v - sv.s) ** 2) / np.var(sv.s):.3f}")
st["knn"] = knn_t; st["d5"] = d5_t
print(st.groupby("m").agg(n=("knn", "size"), knn=("knn", "mean"), pred=("pred", "mean")).round(4).to_string())
st[["knn", "d5"]].to_parquet(f"{OUT}/knn_test.parquet")
