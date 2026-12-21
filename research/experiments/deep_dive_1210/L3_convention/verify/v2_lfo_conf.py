"""VERIFY L3-F7: is the 'family-absent penalty' (s_lfo vs s2) really a family effect? Wells WITHOUT another b12 well of
their family have their family absent from second-stage training in BOTH designs, so any change there is refit /
fold-composition noise. Cross-tab unfamiliar x has-b12-refs, and the fold sizes of the leave-family-out design."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data
D = "/workspace/scratch/dec/"; P = data.TEST_MODE_P
w = data.wells_table().set_index("id")
a = pd.read_parquet(D + "L3_k15_s2_0.35.parquet").s; b = pd.read_parquet(D + "L3_lfo_s_lfo_0.35.parquet").s.reindex(a.index)
ids = a.index; wt_ = w.loc[ids]; fam = wt_.W.astype(str) + "_" + wt_["mode"]; nfam = fam.map(fam.value_counts()) - 1
tr = w[w.part != "b12"]; trc = (tr.W.astype(str) + "_" + tr["mode"]).value_counts(); fam_tr = fam.map(trc).fillna(0).astype(int)
d = (b - a) * 100
def rep(m, lab):
    dd = d[m]; print(f"  {lab:34s} n {int(m.sum()):3d} | s_lfo - s2 = {dd.mean():+.3f} +- {dd.std(ddof=1) / np.sqrt(max(1, len(dd))):.3f} pt | wells moved >0.2pt {int((dd.abs() > 0.2).sum())}")
for un in (True, False):
    for hr in (True, False):
        m = ((fam_tr < 20) == un) & ((nfam >= 1) == hr)
        rep(m, f"{'unfamiliar' if un else 'familiar  '} & {'has b12 refs' if hr else 'no b12 refs '}")
rep(fam_tr == 0, "zero training wells (all)")
rep((fam_tr == 0) & (nfam >= 1), "zero training wells & has b12 refs")
# fold sizes of the two designs (rows with labels, wells)
sys.path.insert(0, "/workspace/scratch/diag/L3_convention")
import stage2, l3lib
from sklearn.model_selection import GroupKFold
R = "/workspace/rogii/work/runs/merged/"
bt = pd.read_parquet(R + "s13s_d10/val/cands_s2.parquet", columns=["id", "counted", "paired"])
tb = bt[bt.counted & bt.paired.notna()].reset_index(drop=True)
famof = l3lib.family_keys(tb.id.unique()).fam0
for name, grp in (("well folds", tb.id), ("family folds", tb.id.map(famof))):
    fold = {}
    for f, (_, te) in enumerate(GroupKFold(n_splits=5).split(tb, tb.paired, grp)):
        for i in tb.loc[te, "id"].unique(): fold[i] = f
    fs = pd.Series(fold); rows = tb.id.map(fold).value_counts().sort_index()
    print(f"{name}: wells per fold {fs.value_counts().sort_index().tolist()} | labelled rows per fold {rows.tolist()} | training share per fold {[round(1 - r / rows.sum(), 3) for r in rows]}")
    if name == "family folds":
        f17 = fs[[i for i in fs.index if famof.get(i) == "1700_rgb"]]
        print(f"   1700_rgb wells all in fold {f17.unique().tolist()}")
        # singleton (no b12 refs) wells: penalty by the training share of their fold
        sing = [i for i in ids if nfam[i] == 0 and i in fold]
        dd = pd.DataFrame({"d": d[sing], "fold": [fold[i] for i in sing]})
        print("   no-refs wells by family fold: " + " | ".join(f"fold {k}: n {len(g)} {g.d.mean():+.3f}" for k, g in dd.groupby("fold")))
