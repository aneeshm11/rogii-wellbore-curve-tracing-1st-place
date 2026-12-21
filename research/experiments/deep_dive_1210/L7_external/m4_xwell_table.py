"""L7 / M4: set-level (transductive) consistency across wells of the same scan family, without labels.
For every candidate, find look-alike candidates (same width+mode family, OTHER wells; similar x position, ink colour,
stroke width, wiggle) and blend the candidate's fused score f with their similarity-weighted mean score f_nb.
This is the 'collective inference / LAME-style smoothing over the test set' idea. Caveat: on b12, f of another well can
come from a stage-2 fold that saw this well's labels (mild leak => optimistic); a NEGATIVE result is therefore conclusive.
Writes m4_xwell_table.parquet (id, ya, k, f, xw_*). Light/medium CPU (sklearn kNN per family, 4 threads)."""
import os, numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
V = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet")
tags = pd.read_parquet("/workspace/scratch/tiff/tags.parquet"); tags["id"] = tags["id"].astype(str)
man = pd.read_csv("/workspace/rogii/data/train_manifest.csv", dtype={"id": str}); part = dict(zip(man.id, man.part))
tags["part"] = tags.id.map(part).fillna("test"); mm = {"RGB": "rgb", "RGBA": "rgba", "1": "bw", "L": "gray", "P": "pal"}
tags["m"] = tags["mode"].map(mm); tr = tags[tags.part.isin([f"b{i:02d}" for i in range(1, 12)])]; cnt = tr.groupby(["W", "m"]).size()
info = tags.set_index("id"); V["id"] = V["id"].astype(str)
V["fam_key"] = [f"{info.at[i,'m']}_{info.at[i,'W']}" for i in V.id]
V["famn"] = [cnt.get((info.at[i, 'W'], info.at[i, 'm']), 0) for i in V.id]
# look-alike space (pixels / colour units); scales chosen a priori, not tuned
Z = np.c_[V.x_mean / 24.0, V.c_r / 40.0, V.c_g / 40.0, V.c_b / 40.0, V.w_mean / 2.0, np.log1p(V.x_std) / 0.5]
Z = np.nan_to_num(Z)
f = V.f.values; fnb = np.full(len(V), np.nan); nnb = np.zeros(len(V))
for key, idx in V.groupby("fam_key").indices.items():
    ids = V.id.values[idx]
    if len(np.unique(ids)) < 2: continue
    k = min(40, len(idx))
    nn = NearestNeighbors(n_neighbors=k).fit(Z[idx]); dist, nb = nn.kneighbors(Z[idx])
    for r in range(len(idx)):
        j = nb[r]; d = dist[r]; other = ids[j] != ids[r]
        j = j[other][:15]; d = d[other][:15]
        if len(j) == 0: continue
        w = np.exp(-0.5 * d ** 2); keep = w > 0.05
        if keep.sum() == 0: continue
        fnb[idx[r]] = float((w[keep] * f[idx[j[keep]]]).sum() / w[keep].sum()); nnb[idx[r]] = keep.sum()
has = ~np.isnan(fnb)
print("rows with look-alikes in other wells: %.3f ; wells with any: %d of %d" % (has.mean(), V.id[has].nunique(), V.id.nunique()))
L = V[(V.counted == 1) & V.paired.notna()]
h = ~np.isnan(fnb[L.index])
from sklearn.metrics import roc_auc_score
y = L.paired.values[h]; print("AUC on counted rows with look-alikes: f %.4f | f_nb %.4f | 0.75f+0.25fnb %.4f" % (
    roc_auc_score(y, L.f.values[h]), roc_auc_score(y, fnb[L.index][h]), roc_auc_score(y, 0.75 * L.f.values[h] + 0.25 * fnb[L.index][h])))
for fam in ("fam", "unf"):
    s = (L.famn.values[h] >= 20) if fam == "fam" else (L.famn.values[h] < 20)
    if s.sum() > 100 and len(np.unique(y[s])) == 2:
        print(f"  {fam}: n {s.sum()} AUC f {roc_auc_score(y[s], L.f.values[h][s]):.4f} f_nb {roc_auc_score(y[s], fnb[L.index][h][s]):.4f} blend {roc_auc_score(y[s], 0.75*L.f.values[h][s]+0.25*fnb[L.index][h][s]):.4f}")
out = V[["id", "ya", "k", "f"]].copy()
for lam in (0.15, 0.3):
    out[f"xw_{int(lam*100)}"] = np.where(has, (1 - lam) * f + lam * np.nan_to_num(fnb), f)
    ch = (out[f"xw_{int(lam*100)}"] >= .35) != (out.f >= .35); print(f"lam {lam}: decisions changed {ch.sum()} rows, counted {int((ch & (V.counted == 1)).sum())}")
out.to_parquet("/workspace/scratch/diag/L7_external/m4_xwell_table.parquet")
