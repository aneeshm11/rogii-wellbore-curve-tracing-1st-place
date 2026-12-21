"""Ink-carve validation on the held-out 1-bit wells (b12, real annotation available).

Round-1 test-focused training cost 1-bit wells coverage (taxonomy: missed curves with no prediction 1.39 -> 1.92 pt on b12 bw),
consistent with pseudo-labels that train never-proposed curves (dashed / faint) as background inside a supervised zone.
For every zone rectangle of a pseudo-label set this script measures
  missed : an annotated curve runs >= MIN_ROWS rows through the zone but the pseudo curves do not follow it (< 50 % of its points
           within 4 px of a pseudo point)  -> the zone trains real ink as background
  ufrac  : share of the zone's rows holding unexplained ink: dark pixels farther than R px from every pseudo curve, after removing
           grid lines (rows / columns that are mostly ink)
and prints the confusion of 'drop if ufrac > t' against 'missed' for several t, plus the supervision lost (zone rows dropped).
  python inkcarve_val.py <pseudo dir> [mode=bw] [min_rows=100]
"""
import sys, os, json
sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.ndimage import binary_dilation
from lib import store, imio

PS = sys.argv[1]
MODE = sys.argv[2] if len(sys.argv) > 2 else "bw"
MIN_ROWS = int(sys.argv[3]) if len(sys.argv) > 3 else 100
R = 4
w = pd.read_parquet(f"{PS}/wells.parquet")
ids = w[(w["mode"] == MODE) & ((w.src == "val") if "src" in w.columns else True)].id.tolist()


def load_np(path):
    z = np.load(path)
    pts, pl, pc, n = z["pts"], z["part_len"], z["part_curve"], int(z["n_curves"])
    curves = [[] for _ in range(n)]; off = 0
    for L, k in zip(pl, pc):
        curves[k].append(pts[off:off + L]); off += L
    return curves, z["zone"].reshape(-1, 4)


rows = []
for wid in ids:
    pc, pz = load_np(f"{PS}/npz/{wid}.npz")
    gc, _ = imio.load_ann(wid)
    S = store.open_store(wid)
    ppts = np.concatenate([np.concatenate(c) for c in pc if c]) if any(pc) else np.zeros((0, 2), np.int32)
    for (x0, y0, x1, y1) in pz:
        x0i, y0i, x1i, y1i = int(max(0, np.floor(x0))), int(max(0, np.floor(y0))), int(min(S.W, np.ceil(x1))), int(min(S.H, np.ceil(y1)))
        if x1i - x0i < 8 or y1i - y0i < 50:
            continue
        inz = (ppts[:, 0] >= x0i - R) & (ppts[:, 0] < x1i + R) & (ppts[:, 1] >= y0i - R) & (ppts[:, 1] < y1i + R)
        zp = ppts[inz]
        tree = cKDTree(zp) if len(zp) else None
        # missed annotated curves in this zone
        missed = 0
        for c in gc:
            if not c:
                continue
            g = np.concatenate(c)
            gi = g[(g[:, 0] >= x0i) & (g[:, 0] < x1i) & (g[:, 1] >= y0i) & (g[:, 1] < y1i)]
            if len(np.unique(gi[:, 1])) < MIN_ROWS:
                continue
            if tree is None:
                missed += 1; continue
            d, _ = tree.query(gi, distance_upper_bound=4.0 + 1e-6)
            if np.isfinite(d).mean() < 0.5:
                missed += 1
        # unexplained ink
        img = S.rows(y0i, y1i)[:, x0i:x1i]
        ink = img.astype(np.int16).mean(axis=2) < 128
        h, wd = ink.shape
        ink[ink.mean(axis=1) > 0.5, :] = False                    # horizontal grid lines / full-width rules
        ink[:, ink.mean(axis=0) > 0.5] = False                    # vertical grid lines
        expl = np.zeros_like(ink)
        if len(zp):
            xs = np.clip(zp[:, 0] - x0i, 0, wd - 1); ys = np.clip(zp[:, 1] - y0i, 0, h - 1)
            expl[ys, xs] = True
            expl = binary_dilation(expl, iterations=R)
        un = ink & ~expl
        ufrac = float((un.sum(axis=1) >= 2).mean())
        rows.append(dict(id=wid, x0=x0i, y0=y0i, x1=x1i, y1=y1i, h=h, missed=missed, ufrac=ufrac))
    S.close()

d = pd.DataFrame(rows)
d["bad"] = d.missed > 0
print(f"{PS} | mode {MODE} | wells {len(ids)} | zones {len(d)} | zones hiding an annotated curve: {int(d.bad.sum())} "
      f"({d.bad.mean():.1%}) | zone rows {int(d.h.sum())}, of bad zones {int(d.h[d.bad].sum())}")
print("ufrac quantiles  clean:", np.round(d.ufrac[~d.bad].quantile([.25, .5, .75, .9]).values, 3), " bad:", np.round(d.ufrac[d.bad].quantile([.25, .5, .75, .9]).values, 3))
for t in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40):
    drop = d.ufrac > t
    tp = int((drop & d.bad).sum()); fp = int((drop & ~d.bad).sum())
    print(f"  drop if ufrac > {t:.2f}: bad zones removed {tp}/{int(d.bad.sum())} | clean zones lost {fp}/{int((~d.bad).sum())} "
          f"| supervision rows kept {1 - d.h[drop].sum() / d.h.sum():.1%} | bad share after {(d.bad & ~drop).sum() / max(1, (~drop).sum()):.1%}")
d.to_parquet(f"/workspace/scratch/g1/res/inkcarve_{os.path.basename(PS.rstrip('/'))}_{MODE}.parquet")
