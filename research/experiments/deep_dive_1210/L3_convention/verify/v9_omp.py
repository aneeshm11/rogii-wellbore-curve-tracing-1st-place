"""VERIFY L3-F11: wall time of ONE production LightGBM fit (fold 0 of the seam_ctrl assignment, d10 table) under the
current OMP_WAIT_POLICY (set by the caller), and the predictions' checksum (must not depend on the policy)."""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
import stage2
P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}; FE = list(stage2.FEATS)
b = stage2.load_table("/workspace/rogii/work/runs/merged/s13s_d10/val"); tb = b[b.counted & b.paired.notna()].reset_index(drop=True)
fold = {}
for f, (a, te) in enumerate(GroupKFold(n_splits=5).split(tb, tb.paired, tb.id)):
    for w in tb.loc[te, "id"].unique(): fold[w] = f
x = tb[tb.id.map(fold) != 0]
t0 = time.time()
m = lgb.LGBMClassifier(**P2).fit(x[FE], x.paired)
p = m.predict_proba(tb.loc[tb.id.map(fold) == 0, FE])[:, 1]
s2 = pd.read_parquet("/workspace/rogii/work/runs/merged/s13s_d10/val/cands_s2.parquet", columns=["id", "ya", "k", "s2"]).set_index(["id", "ya", "k"]).s2
ref = s2.reindex(pd.MultiIndex.from_frame(tb.loc[tb.id.map(fold) == 0, ["id", "ya", "k"]])).values
print(f"OMP_WAIT_POLICY={os.environ.get('OMP_WAIT_POLICY', '<unset>')} | fit+predict {time.time() - t0:.1f}s | rows {len(x)} | max |p - s2| {np.nanmax(np.abs(p - ref)):.2e} | sum p {p.sum():.6f}", flush=True)
