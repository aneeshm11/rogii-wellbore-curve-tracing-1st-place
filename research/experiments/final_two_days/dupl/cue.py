import sys; sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd, lightgbm as lgb, json, glob
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from lib import data
L = "/workspace/scratch/fx/dupl"; S = pd.read_parquet(f"{L}/sector_wells3.parquet"); w = data.wells_table().set_index("id"); t = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{L}/trk_b*.parquet")], ignore_index=True)
B = S[(S["style"] == "B green solid") & S.kk.isin([7, 8])].copy(); tt = t[t.id.isin(B.index)]; c = tt.groupby("id").apply(lambda d: pd.Series(dict(ncol=d[["x0", "x1"]].drop_duplicates().shape[0], xmin=d.x0.min(), xmax=d.x1.max(), other=d[~(d.x0.between(740, 800) & d.x1.between(1080, 1130))].groupby(["x0", "x1"]).k.median().sum())), include_groups=False)
sc = tt[tt.x0.between(740, 800) & tt.x1.between(1080, 1130)].groupby("id")[["x0", "x1"]].median(); B = B.join(c).join(sc.add_prefix("s_")); B["rgba"] = (B["mode"] == "rgba").astype(int); B["bpr"] = B.fsize / B.H; B["nzone"] = w.n_zone.reindex(B.index); B["cov"] = (w.zone_ymax - w.zone_ymin).reindex(B.index) / B.H; B["top"] = w.zone_ymin.reindex(B.index)
img = ["H", "fsize", "bpr", "rgba", "green_gap", "black_gap", "nsig", "s_x0", "s_x1"]; gt = ["ncol", "xmin", "xmax", "other", "nzone", "cov", "top"]
for nm, y, sub in (("K = 8 against 7, all style B", B.kk == 8, B), ("exact double (8) against 7", None, B[(B.kk == 7) | B.exact])):
    y = (sub.kk == 8).astype(int).values
    for fn, F in (("picture only", img), ("picture + annotated layout", img + gt)):
        o = np.zeros(len(sub))
        for s_ in range(3):
            for a, b in StratifiedKFold(5, shuffle=True, random_state=s_).split(sub, y): o[b] += lgb.LGBMClassifier(n_estimators=150, num_leaves=7, learning_rate=.04, min_child_samples=12, subsample=.8, subsample_freq=1, colsample_bytree=.7, verbose=-1, n_jobs=4).fit(sub.iloc[a][F], y[a]).predict_proba(sub.iloc[b][F])[:, 1]
        print(f"{nm}: {len(sub)} wells, share of 8 {y.mean():.2f} | {fn}: AUC {roc_auc_score(y, o):.3f}")
print(B.groupby(["rgba", "kk"]).size().unstack()); print(B.groupby("kk")[img + gt].median().round(2).T.to_string())
