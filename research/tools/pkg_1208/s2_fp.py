"""Keep/drop stage with a FAMILY PRIOR built from the annotations of the training wells of the same (width, mode) family.
Well-grouped CV (family present among the stage's own training wells) and leave-family-out.
  bash cpu.sh 8 s2_fp.py <val_pred_dir> <out.parquet>"""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools"); sys.path.insert(0, "/workspace/scratch/pkg")
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, log_loss
from lib import data
import stage2, fam_prior as fp
PRED, OUT = sys.argv[1], sys.argv[2]
P2 = {**stage2.LGB, "n_estimators": 800, "num_leaves": 31, "min_child_samples": 60}
t0 = time.time(); d = stage2.load_table(PRED); FE = list(stage2.FEATS); Wt = data.wells_table(); W = Wt.set_index("id")
st = pd.read_parquet("/workspace/scratch/pkg/gtstats.parquet"); maps = fp.build_maps(st, W, Wt[Wt.part != "b12"].id.values)
d = fp.add_features(d, maps, W)
tr = d[d.counted & d.paired.notna()].reset_index(drop=True); y = tr.paired.values
fam = (W.loc[tr.id, "W"].astype(str) + "_" + W.loc[tr.id, "mode"]).values; famd = (W.loc[d.id, "W"].astype(str) + "_" + W.loc[d.id, "mode"]).values
print(f"{len(maps)} families with training wells | candidates with a family prior: {(tr.fp_n > 0).mean():.3f} (>= 20 wells: {(tr.fp_n >= 20).mean():.3f}) | {time.time() - t0:.0f}s", flush=True)
for f in fp.FP:
    m = tr[f].notna() & (tr.fp_n >= 3)
    print(f"   {f:11s} AUC alone {roc_auc_score(y[m], tr[f][m]):.4f} | among candidates the class head scores 0.2-0.8: {roc_auc_score(y[m & (tr.prob > 0.2) & (tr.prob < 0.8)], tr[f][m & (tr.prob > 0.2) & (tr.prob < 0.8)]):.4f}")
out = d[["id", "ya", "k"]].copy()
F_WG = list(GroupKFold(n_splits=5).split(tr, y, tr.id)); F_LFO = list(GroupKFold(n_splits=8).split(tr, y, fam))
def run(name, folds, F, by_family):
    oof = np.zeros(len(tr)); col = np.full(len(d), np.nan); imp = np.zeros(len(F))
    for a, b in folds:
        m = lgb.LGBMClassifier(**P2).fit(tr.loc[a, F], y[a]); oof[b] = m.predict_proba(tr.loc[b, F])[:, 1]; imp += m.booster_.feature_importance("gain")
        mk = np.isin(famd, np.unique(fam[b])) if by_family else d.id.isin(set(tr.loc[b, "id"])).values
        col[mk] = m.predict_proba(d.loc[mk, F])[:, 1]
    out[name] = col
    top = ", ".join(f"{F[i]}:{imp[i] / imp.sum():.3f}" for i in np.argsort(-imp)[:8])
    print(f"{name:10s} AUC {roc_auc_score(y, oof):.5f} | logloss {log_loss(y, np.clip(oof, 1e-4, 1 - 1e-4)):.5f} | {time.time() - t0:.0f}s | top: {top}", flush=True)
    if any(f in fp.FP for f in F): print("            gain share of the prior features:", round(float(sum(imp[i] for i, f in enumerate(F) if f in fp.FP) / imp.sum()), 4))
run("wg_fp", F_WG, FE + fp.FP, False); run("lfo_fp", F_LFO, FE + fp.FP, True)
run("wg_fp_noid", F_WG, [f for f in FE if f not in ("Wimg", "mode_id")] + fp.FP, False)
out.to_parquet(OUT)
