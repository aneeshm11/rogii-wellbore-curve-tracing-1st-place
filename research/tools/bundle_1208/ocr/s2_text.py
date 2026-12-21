"""Keep/drop model with printed curve names as features.  Per curve (chain): for each curve type the number of type words
within 200 px (loose association, `bound_val.parquet`) and the same from the strict one-to-one attachment
(`labels_val.parquet`).  Same folds as every controlled comparison; s0 = production features, sX = with the text features."""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import stage2
R = "/workspace/rogii/work/runs/merged/"; O = "/workspace/scratch/ocr/"
P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}; FE = list(stage2.FEATS)
b = stage2.load_table(R + "s13s_d10/val"); bd = pd.read_parquet(O + "bound_val.parquet")[["id", "ch", "n_types", "n_words", "types"]]; lab = pd.read_parquet(O + "labels_val.parquet")
TY = ["GR", "ROP", "TENS", "GAS", "AMP", "DEN", "NEU", "CALI", "CCL", "DT", "RESD", "RES", "WOB", "BS", "PE", "DCOR", "TEMP", "SP"]
for t in TY: bd["tx_" + t] = bd.types.fillna("").str.split(",").map(lambda v: float(t in v))
b = b.merge(bd.drop(columns=["types"]), on=["id", "ch"], how="left")
att = lab[lab.ch >= 0]; sa = att.groupby(["id", "ch"]).type.agg(lambda v: v.value_counts().index[0]).rename("stype").reset_index(); na = att.groupby(["id", "ch"]).size().rename("tx_nstrict").reset_index()
b = b.merge(sa, on=["id", "ch"], how="left").merge(na, on=["id", "ch"], how="left")
for t in TY: b["ts_" + t] = (b.stype == t).astype(np.float32)
wl = lab[lab.n > 0].groupby("id").type.nunique().rename("tx_welltypes"); b["tx_welltypes"] = b.id.map(wl).fillna(0).astype(np.float32)
FX = ["n_types", "n_words", "tx_nstrict", "tx_welltypes"] + ["tx_" + t for t in TY] + ["ts_" + t for t in TY]
for c in FX: b[c] = b[c].fillna(0).astype(np.float32)
FT = FE + FX; print("rows", len(b), "| candidates of curves near a type word", int((b.n_types > 0).sum()), "| strictly attached", int((b.tx_nstrict > 0).sum()), flush=True)
tb = b[b.counted & b.paired.notna()].reset_index(drop=True); fold = {}
for f, (a, te) in enumerate(GroupKFold(n_splits=5).split(tb, tb.paired, tb.id)):
    for w in tb.loc[te, "id"].unique(): fold[w] = f
b["s0"] = np.nan; b["sX"] = np.nan; t0 = time.time()
for f in range(5):
    tr = tb.id.map(fold) != f; m = (b.id.map(fold) == f) | (~b.id.isin(fold.keys()) & (f == 0))
    b.loc[m, "s0"] = lgb.LGBMClassifier(**P2).fit(tb.loc[tr, FE], tb.loc[tr, "paired"]).predict_proba(b.loc[m, FE])[:, 1]
    mdl = lgb.LGBMClassifier(**P2).fit(tb.loc[tr, FT], tb.loc[tr, "paired"]); b.loc[m, "sX"] = mdl.predict_proba(b.loc[m, FT])[:, 1]
    print(f"fold {f} done | {time.time() - t0:.0f}s", flush=True)
imp = pd.Series(mdl.booster_.feature_importance("gain"), index=FT); imp = imp / imp.sum(); print("gain share of all text features (last fold): %.4f | largest:" % imp[FX].sum(), imp[FX].sort_values(ascending=False).head(8).round(4).to_dict())
b[["id", "ya", "k", "s0", "sX"]].to_parquet(O + "s2_text.parquet"); print("written")
