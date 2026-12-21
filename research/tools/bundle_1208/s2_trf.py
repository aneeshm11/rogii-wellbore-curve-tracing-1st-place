"""Keep/drop model with the transplant's side information (did a base candidate of an exact-colour bundle find a colour
strand as partner, that strand's prob, their agreement, counts of confident colour strands and base candidates in the
region).  Same folds as every controlled comparison; sB = production features, sT = with the side features."""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import stage2
R = "/workspace/rogii/work/runs/"; V = sys.argv[1]; TF = pd.read_parquet(sys.argv[2]).drop_duplicates(["id", "ya", "k"])
P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}; FE = list(stage2.FEATS)
b = stage2.load_table(R + "merged/s13s_d10/val"); tb = b[b.counted & b.paired.notna()].reset_index(drop=True)
fold = {}
for f, (a, te) in enumerate(GroupKFold(n_splits=5).split(tb, tb.paired, tb.id)):
    for w in tb.loc[te, "id"].unique(): fold[w] = f
t = stage2.load_table(R + "merged/" + V + "/val").merge(TF, on=["id", "ya", "k"], how="left")
t["tr_in"] = t.tr_matched.notna().astype(np.float32)
for c in ("tr_matched", "tr_cprob", "tr_F", "tr_nc50", "tr_nb50", "tr_nc", "tr_nb"): t[c] = t[c].fillna(-1).astype(np.float32)
t["tr_dn"] = np.where(t.tr_in > 0, t.tr_nc50 - t.tr_nb50, 0).astype(np.float32)
FT = FE + ["tr_in", "tr_matched", "tr_cprob", "tr_F", "tr_nc50", "tr_nb50", "tr_dn"]
print("rows", len(t), "| with side features", int(t.tr_in.sum()), flush=True); t["sB"] = np.nan; t["sT"] = np.nan; t0 = time.time()
for f in range(5):
    tr_ids = {w for w, ff in fold.items() if ff != f}; te_ids = {w for w, ff in fold.items() if ff == f}
    m = t.id.isin(te_ids) | (~t.id.isin(fold.keys()) & (f == 0)); y = t[t.counted & t.paired.notna() & t.id.isin(tr_ids)]
    t.loc[m, "sB"] = lgb.LGBMClassifier(**P2).fit(y[FE], y.paired).predict_proba(t.loc[m, FE])[:, 1]
    mdl = lgb.LGBMClassifier(**P2).fit(y[FT], y.paired); t.loc[m, "sT"] = mdl.predict_proba(t.loc[m, FT])[:, 1]
    print(f"fold {f} done | {time.time() - t0:.0f}s", flush=True)
imp = pd.Series(mdl.booster_.feature_importance("gain"), index=FT); imp = imp / imp.sum(); print("gain share of the side features (last fold):", imp[["tr_in", "tr_matched", "tr_cprob", "tr_F", "tr_nc50", "tr_nb50", "tr_dn"]].round(4).to_dict())
t[["id", "ya", "k", "sB", "sT"]].to_parquet(f"/workspace/scratch/bundle/trf_{V}.parquet"); print("written")
