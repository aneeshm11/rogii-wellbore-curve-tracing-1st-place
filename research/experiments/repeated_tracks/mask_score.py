"""Keep/drop scores for the single-copy candidate table of one member:
  mask_score.py <mask merged dir> <member's own held-out merged dir> <member's production model>
test wells: the production model; held-out (b12) wells: a model fitted on the member's held-out table WITHOUT the flagged wells
(same parameters as production), so their scores are out of sample."""
import sys, os, json
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools"); sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd, lightgbm as lgb
import stage2, repfix
from lib import data
M, VAL, MODEL = sys.argv[1:4]
REP = repfix.load()
d = stage2.load_table(M)
b12 = set(data.wells_table().query("part == 'b12'").id)
bst = lgb.Booster(model_file=MODEL)
mf = json.load(open(MODEL + ".json")).get("feats", stage2.FEATS) if os.path.exists(MODEL + ".json") else stage2.FEATS
if "dom" in mf: d["dom"] = 0.0                                # production model with a data-source flag: own candidates = 0
d["s2"] = bst.predict(d[mf])
isv = d.id.isin(b12)
if isv.any():
    v = stage2.load_table(VAL).assign(dom=0.0); tr = v[v.counted & v.paired.notna() & ~v.id.isin(set(REP))]
    P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}
    oof = lgb.LGBMClassifier(**P2).fit(tr[mf], tr.paired)
    d.loc[isv, "s2"] = oof.predict_proba(d.loc[isv, mf])[:, 1]
    print(f"held-out wells {d[isv].id.nunique()}: out-of-sample model fitted on {len(tr)} candidates of {tr.id.nunique()} wells")
d.to_parquet(f"{M}/cands_s2.parquet")
print(f"scored {len(d)} candidates of {d.id.nunique()} wells | mean s2 {d.s2.mean():.3f} | share >= 0.35: {(d.s2 >= 0.35).mean():.3f}")
