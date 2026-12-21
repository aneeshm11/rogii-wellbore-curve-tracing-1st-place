"""Keep/drop model with the export fingerprint of the scan file as features (compression, rows per strip, resolution tags,
number of tags, bytes per pixel, how many training wells share the fingerprint).  Same folds; s0 production, sG with them."""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import stage2
from lib import data
R = "/workspace/rogii/work/runs/merged/"; P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}; FE = list(stage2.FEATS)
t = pd.read_parquet("/workspace/scratch/tiff/tags.parquet"); w = data.wells_table().set_index("id"); t["part"] = t.id.map(w.part).fillna("test")
t["bpp"] = t.fsize / (t.W * t.H); t["fp"] = t.comp.astype(str) + "|" + t.rps.astype(str) + "|" + t.has_res.astype(str) + "|" + t.ntags.astype(str)
tr = t[(t.part != "test") & (t.part != "b12")]; t["tg_nfp"] = t.fp.map(tr.fp.value_counts()).fillna(0).astype(np.float32)
t["tg_res"] = t.has_res.astype(np.float32); t["tg_xres"] = t.xres.fillna(0).astype(np.float32); t["tg_comp"] = t.comp.astype(np.float32); t["tg_rps"] = t.rps.astype(np.float32)
t["tg_ntags"] = t.ntags.astype(np.float32); t["tg_bpp"] = t.bpp.astype(np.float32); t["tg_strip"] = (t.rps * t.W).astype(np.float32)
FX = ["tg_res", "tg_xres", "tg_comp", "tg_rps", "tg_ntags", "tg_bpp", "tg_strip", "tg_nfp"]
b = stage2.load_table(R + "s13s_d10/val").merge(t[["id"] + FX], on="id", how="left"); FT = FE + FX
tb = b[b.counted & b.paired.notna()].reset_index(drop=True); fold = {}
for f, (a, te) in enumerate(GroupKFold(n_splits=5).split(tb, tb.paired, tb.id)):
    for wl in tb.loc[te, "id"].unique(): fold[wl] = f
b["s0"] = np.nan; b["sG"] = np.nan; t0 = time.time()
for f in range(5):
    trm = tb.id.map(fold) != f; m = (b.id.map(fold) == f) | (~b.id.isin(fold.keys()) & (f == 0))
    b.loc[m, "s0"] = lgb.LGBMClassifier(**P2).fit(tb.loc[trm, FE], tb.loc[trm, "paired"]).predict_proba(b.loc[m, FE])[:, 1]
    mdl = lgb.LGBMClassifier(**P2).fit(tb.loc[trm, FT], tb.loc[trm, "paired"]); b.loc[m, "sG"] = mdl.predict_proba(b.loc[m, FT])[:, 1]
    print(f"fold {f} done | {time.time() - t0:.0f}s", flush=True)
imp = pd.Series(mdl.booster_.feature_importance("gain"), index=FT); imp = imp / imp.sum(); print("gain share of the file features (last fold): %.4f |" % imp[FX].sum(), imp[FX].round(4).to_dict())
b[["id", "ya", "k", "s0", "sG"]].to_parquet("/workspace/scratch/bundle/s2_tags.parquet"); print("written")
