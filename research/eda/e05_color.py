"""EDA 05: which ink do annotators trace? For RGB wells: colour class of every annotated curve, and how much curve-like
coloured ink inside the zone is NOT explained by any annotated curve (a proxy for unannotated curves in the zone)."""
import os, sys, json, time
import numpy as np, pandas as pd, cv2
from multiprocessing import get_context
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, store, geom

NAMES = ["black", "gray", "red", "orange", "yellow", "green", "cyan", "blue", "magenta"]


def classify(rgb):
    """rgb (n,3) uint8 -> class index (see NAMES); -1 = paper (near white)."""
    x = rgb.astype(np.float32) / 255.0
    mx = x.max(1); mn = x.min(1); sat = (mx - mn) / np.maximum(mx, 1e-6)
    out = np.full(len(x), -1, np.int64)
    dark = mx < 0.35
    out[dark] = 0
    grayish = (~dark) & (sat < 0.25) & (mx < 0.85)
    out[grayish] = 1
    col = (~dark) & (sat >= 0.25)
    hsv = cv2.cvtColor(rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
    h = hsv[:, 0].astype(np.float32) * 2.0
    bins = [(345, 360, 2), (0, 15, 2), (15, 40, 3), (40, 70, 4), (70, 165, 5), (165, 200, 6), (200, 265, 7), (265, 345, 8)]
    for a, b, k in bins:
        out[col & (h >= a) & (h < b)] = k
    return out


def one(wid):
    try:
        ann = data.Ann(wid)
        st = store.open_store(wid)
        H, W = st.H, st.W
        za, zb = float(ann.zone[:, 1].min()), float(ann.zone[:, 3].max())
        rng = np.random.default_rng(abs(hash(wid)) % 2**32)
        ys = np.unique((rng.uniform(za, max(za + 1, zb - 800), 6) // 800 * 800).astype(int))
        curve_cls = {}; unexpl = np.zeros(len(NAMES)); expl = np.zeros(len(NAMES)); zone_px = 0
        for y0 in ys:
            y0 = int(max(0, min(y0, H - 800))) if H > 800 else 0
            img = st.crop(y0, y0 + 800, 0, W)
            lohi, zone, ids = ann.crop(y0, y0 + 800, 0, W)
            cls = classify(img.reshape(-1, 3)).reshape(800, W)
            near = np.zeros((800, W), bool)
            xs = np.arange(W)[None, :]
            for k in range(len(lohi)):
                lo = lohi[k, :, 0][:, None]; hi = lohi[k, :, 1][:, None]
                m = (xs >= lo - 1.5) & (xs <= hi + 1.5)
                near |= (xs >= lo - 6) & (xs <= hi + 6)
                c = cls[m]; c = c[c >= 0]
                if len(c) > 30:
                    curve_cls.setdefault(int(ids[k]), []).append(np.bincount(c, minlength=len(NAMES)))
            near = cv2.dilate(near.astype(np.uint8), np.ones((9, 1), np.uint8)) > 0
            zm = np.zeros((800, W), bool)
            for x0, yy0, x1, yy1 in zone:
                zm[max(0, int(yy0)):max(0, int(yy1) + 1), max(0, int(x0)):max(0, int(x1) + 1)] = True
            zone_px += int(zm.sum())
            for k in range(2, len(NAMES)):          # coloured classes only (black / gray are confounded by the grid)
                mk = (cls == k) & zm
                unexpl[k] += int((mk & ~near).sum()); expl[k] += int((mk & near).sum())
        dom = {k: int(np.sum(v, 0).argmax()) for k, v in curve_cls.items()}
        st.close()
        return dict(id=wid, n_curves_seen=len(dom), dom=json.dumps(dom), zone_px=zone_px,
                    **{f"un_{NAMES[k]}": unexpl[k] for k in range(2, len(NAMES))}, **{f"ex_{NAMES[k]}": expl[k] for k in range(2, len(NAMES))})
    except Exception as e:
        return dict(id=wid, err=repr(e)[:200])


if __name__ == "__main__":
    w = data.wells_table()
    v = w[(w.part == "b12") & (w["mode"].isin(["rgb", "rgba", "pal"]))]
    v = v.sample(min(220, len(v)), random_state=0)
    t0 = time.time()
    with get_context("fork").Pool(8) as pool:
        res = pool.map(one, v.id.tolist(), chunksize=2)
    d = pd.DataFrame(res).merge(w[["id", "mode"]], on="id")
    d.to_parquet("/workspace/rogii/work/eda/out/e05_color.parquet")
    if "err" in d.columns: print("errors:", int(d.err.notna().sum()))
    doms = np.concatenate([list(json.loads(s).values()) for s in d.dom.dropna()]) if d.dom.notna().any() else np.zeros(0, int)
    print(f"{len(d)} wells, {len(doms)} annotated curves seen, {time.time() - t0:.0f}s")
    vc = pd.Series(doms).map(lambda k: NAMES[k]).value_counts(normalize=True).round(3)
    print("dominant ink class of annotated curves:", vc.to_dict())
    tot_un = {n: d[f"un_{n}"].sum() for n in NAMES[2:]}; tot_ex = {n: d[f"ex_{n}"].sum() for n in NAMES[2:]}
    print("coloured ink inside the zone: share NOT within 6 px of an annotated curve, by colour:")
    for n in NAMES[2:]:
        print(f"   {n:8s} unexplained {tot_un[n] / max(1, tot_un[n] + tot_ex[n]):.3f}   (ink px {int(tot_un[n] + tot_ex[n])})")
    d["un_all"] = sum(d[f"un_{n}"] for n in NAMES[2:]); d["ex_all"] = sum(d[f"ex_{n}"] for n in NAMES[2:])
    d["frac_un"] = d.un_all / (d.un_all + d.ex_all).clip(lower=1)
    print("per-well share of unexplained coloured ink: quantiles", d.frac_un.quantile([.1, .25, .5, .75, .9]).round(3).tolist())
    print("wells with > 30% unexplained coloured ink:", round(float((d.frac_un > 0.3).mean()), 3), "| by mode:", d.groupby("mode").frac_un.median().round(3).to_dict())
