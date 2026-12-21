"""Evidence step for 'template retrieval': is the zone (which tracks the annotator worked in) of a held-out well better
predicted by the annotated zones of the training wells with the same width and mode than by the model's own zone head?"""
import sys, os, time
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import data, imio, infer
import stage2
PRED = "/workspace/rogii/work/runs/merged/s06m2_c03_c04/val"
W = data.wells_table().set_index("id")
def zvec(wid):
    Wd = int(W.loc[wid, "W"]); z = np.zeros(Wd, np.float32)
    try: _, zone = imio.load_ann(wid)
    except Exception: return None
    for x0, y0, x1, y1 in zone:
        z[max(0, int(round(x0))): min(Wd, int(round(x1)) + 1)] = 1.0
    return z
tr = W[W.part != "b12"]; groups = {k: list(g.index) for k, g in tr.groupby(["W", "mode"])}
b12 = [f[:-4] for f in sorted(os.listdir(PRED)) if f.endswith(".npz") and ".part" not in f]
rows = []; t0 = time.time(); cache = {}
for wid in b12:
    z = zvec(wid)
    if z is None: continue
    Wd, mo = int(W.loc[wid, "W"]), W.loc[wid, "mode"]; nb = groups.get((Wd, mo), [])
    ws = infer.load_dump(f"{PRED}/{wid}.npz"); zw, _ = stage2.zone_profiles(ws)
    zm = np.repeat(zw.astype(np.float32), 8)[:Wd] if zw is not None else None
    if zm is not None and len(zm) < Wd: zm = np.pad(zm, (0, Wd - len(zm)), mode="edge")
    r = dict(id=wid, fam=len(nb), mode=mo, W=Wd, zfrac=float(z.mean()))
    if zm is not None:
        b = zm >= 0.5; r["iou_model"] = float((b & (z > 0)).sum() / max(1, (b | (z > 0)).sum())); r["brier_model"] = float(((zm - z) ** 2).mean())
    if nb:
        Z = []
        for j in nb[:200]:
            if j not in cache: cache[j] = zvec(j)
            if cache[j] is not None: Z.append(cache[j])
        Z = np.stack(Z); zn = Z.mean(0); b = zn >= 0.5
        r["iou_nb"] = float((b & (z > 0)).sum() / max(1, (b | (z > 0)).sum())); r["brier_nb"] = float(((zn - z) ** 2).mean())
        # best single neighbour (how similar is the most similar annotated zone?) and the nearest by zone-head agreement (label-free choice)
        ious = (Z.astype(bool) & (z > 0)).sum(1) / np.maximum(1, (Z.astype(bool) | (z > 0)).sum(1)); r["iou_best_nb"] = float(ious.max()); r["iou_med_nb"] = float(np.median(ious))
        if zm is not None:
            agree = -((Z - zm[None]) ** 2).mean(1); j = int(np.argmax(agree)); r["iou_pick_nb"] = float(ious[j])
            zc = 0.5 * zm + 0.5 * zn; b = zc >= 0.5; r["iou_comb"] = float((b & (z > 0)).sum() / max(1, (b | (z > 0)).sum()))
        r["nb_consistency"] = float(np.mean(np.minimum(zn, 1 - zn)))          # 0 = every neighbour has the same zone
    rows.append(r)
d = pd.DataFrame(rows); d.to_parquet("/workspace/scratch/lift/zone_retr.parquet")
pd.set_option("display.width", 250)
d["fc"] = pd.cut(d.fam, [-1, 0, 4, 19, 99, 1e9], labels=["0", "1-4", "5-19", "20-99", "100+"])
print(f"{len(d)} wells | {time.time() - t0:.0f}s")
print(d.groupby("fc", observed=True)[["iou_model", "iou_nb", "iou_comb", "iou_best_nb", "iou_med_nb", "iou_pick_nb", "brier_model", "brier_nb", "nb_consistency"]].mean().round(3).to_string())
print(d.groupby("fc", observed=True).size().to_dict())
m = d.iou_nb.notna()
print("wells where the neighbours' zone is better than the model's by > 0.1 IoU:", int((d[m].iou_nb > d[m].iou_model + 0.1).sum()), "| worse by > 0.1:", int((d[m].iou_nb < d[m].iou_model - 0.1).sum()), "of", int(m.sum()))
print("model zone IoU < 0.7:", int((d.iou_model < 0.7).sum()), "wells; of these the neighbours reach >= 0.9 in", int(((d.iou_model < 0.7) & (d.iou_nb >= 0.9)).sum()), "and the best single neighbour in", int(((d.iou_model < 0.7) & (d.iou_best_nb >= 0.9)).sum()))
