"""Render examples of never-proposed annotated curves (class 'none', on ink >= 0.8, >= 400 px): window crop around the
annotation, annotation red, kept curves blue, all dump candidates (any score) thin green.
  python viz_miss.py <n examples> <out dir>"""
import sys, os, math
sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
import variants_g1 as V
import miss_cov as MC
from lib import store

M = V.L.official()
n_ex, out = int(sys.argv[1]), sys.argv[2]; os.makedirs(out, exist_ok=True)
D = pd.read_parquet("/workspace/scratch/g1/dc/missfeat_b12.parquet")
ex = D[(D.cls == "none") & (D.ink >= 0.8) & (D.n_pts >= 400)]
ex = ex.groupby("id").head(1).sample(n=min(n_ex, ex.id.nunique()), random_state=3)
sol = V.L.sol_b12().set_index("id")
for r in ex.itertuples():
    wid, ya, j = r.id, int(r.ya), int(r.j)
    zone = np.asarray(M._parse_zone(sol.loc[wid, "zone"]), float); gt = M._parse_curves(sol.loc[wid, "curves"], ValueError, "gt")
    zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], ya); zc[:, 3] = np.minimum(zc[:, 3], ya + M.WINDOW); zc = zc[zc[:, 3] > zc[:, 1]]
    G = M._Parts(gt).window(zc); g = G[j].pts
    ws = V.L.windows_of(wid, V.KM[wid]); w = [w_ for w_ in ws if w_["ya"] <= ya + 800 < w_["ya"] + 1700]
    kept, _ = V.L.pack_ident([V.L.wc_ident(w_, **MC.DEC) for w_ in ws])
    allc = [c["parts"] for w_ in ws for c in V.L.wc_ident(w_, tau=0.0, **MC.DEC)]
    x0 = max(0, int(g[:, 0].min()) - 150); x1 = int(g[:, 0].max()) + 150; y0 = int(g[:, 1].min()) - 40; y1 = min(int(g[:, 1].max()) + 40, y0 + 1400)
    st = store.open_store(wid); img = Image.fromarray(st.crop(y0, y1, x0, x1)).convert("RGB")
    dr = ImageDraw.Draw(img)
    def draw(parts, col, wdt):
        for p in parts:
            p = np.asarray(p, float)
            m = (p[:, 1] >= y0) & (p[:, 1] <= y1)
            if m.sum() < 2:
                continue
            q = p[m] - np.array([x0, y0]); dr.line([tuple(t) for t in q], fill=col, width=wdt)
    for parts in allc:
        draw(parts, (0, 170, 0), 1)
    for c in kept:
        draw(c, (0, 0, 255), 1)
    ss = g[(g[:, 1] >= y0) & (g[:, 1] <= y1)] - np.array([x0, y0])
    for t in ss[::3]:
        dr.point(tuple(t), fill=(255, 0, 0))
    mode = V.MODE_OF.get(wid, "?")
    img.save(f"{out}/{wid}_{ya}_{mode}.png"); print(wid, ya, mode, "crop", x0, x1, y0, y1, "| ink", round(r.ink, 2), "| n_g", r.n_g)
