"""L8: error structure of the b12 wells of weak families (kept count vs annotated count per scored window, kept precision,
annotated candidates dropped, pair F) and the annotators' per-window counts in the training wells of rgb_1650 / rgb_1700
against our kept counts on b12 and test. Light job."""
import numpy as np, pandas as pd
pd.set_option("display.width", 220)
OUT = "/workspace/scratch/diag/L8_testside"; S = "/workspace/scratch/diag/shared"
sv = pd.read_parquet(f"{OUT}/val_wells_pred.parquet"); st = pd.read_parquet(f"{OUT}/test_wells_pred.parquet")
v = pd.read_parquet(f"{S}/best_val_table.parquet", columns=["id", "ya", "k", "f", "paired", "counted", "bestF", "ng_win", "zfrac"])
for fk in ["pal_869", "rgb_1650", "pal_909", "bw_1888", "pal_960", "bw_1792"]:
    ids = sv.index[sv.fam_key == fk]
    rows = []
    for i in ids:
        g = v[v.id == i]; c = g[g.counted]; k = c[c.f >= 0.35]; dr = c[c.f < 0.35]
        nsc = g[g.ng_win > 0].ya.nunique(); ann = g[g.ng_win > 0].groupby("ya").ng_win.first().sum()
        rows.append((i, sv.loc[i, "s"], sv.loc[i, "pred_oof"], nsc, ann / max(nsc, 1), len(k) / max(nsc, 1), k.paired.mean(), int((dr.paired == 1).sum()),
                     k[k.paired == 1].bestF.mean(), (k.paired == 1).sum() / max(ann, 1)))
    r = pd.DataFrame(rows, columns=["id", "s", "pred_oof", "nwin_sc", "ann_pw", "kept_cnt_pw", "kept_prec", "dropped_annot", "pairF", "recall_by_kept"]).set_index("id")
    t = st[st.fam_key == fk]
    print(f"\n{fk}: b12 {len(ids)} wells (mean {r.s.mean():.3f}), test {len(t)} wells predicted {t.pred.mean():.3f}"); print(r.round(3).to_string())
ann = pd.read_parquet(f"{OUT}/ann_pw_all.parquet")
for fk in ["rgb_1650", "rgb_1700"]:
    m, W = fk.split("_"); W = int(W)
    tr = ann[(ann.W == W) & (ann["mode"] == m) & (ann.part != "b12")]
    print(f"\n{fk}: training wells {len(tr)}; annotated curves per scored window (rounded):", tr.ann_pw.round().value_counts().sort_index().to_dict())
    b = sv[sv.fam_key == fk].assign(ann_r=lambda d: d.lab_ann_pw.round())
    print(b.groupby("ann_r").agg(n=("s", "size"), s=("s", "mean"), kin=("kin_pw", "mean"), kin_min=("kin_pw", "min"), kin_max=("kin_pw", "max")).round(3).to_string())
    bins = [0, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 8, 20]
    print("kept in-zone per window histogram", bins, "test:", np.histogram(st[st.fam_key == fk].kin_pw, bins=bins)[0].tolist(), "b12:", np.histogram(b.kin_pw, bins=bins)[0].tolist())
