"""L8: render one 1,600-row window of a test well with every candidate of submission 15's dump drawn on it (green = kept,
f >= 0.35; red = dropped; label = f), downscaled.  python view.py <id> <window index or -1 = middle> <out.png>"""
import sys, os
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
sys.path.insert(0, "/workspace/rogii/work")
from lib import infer, store
wid, wi, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
S = "/workspace/scratch/diag/shared"
side = "test" if os.path.exists(f"{S}/best_test/{wid}.npz") else "val"
ws = infer.load_dump(f"{S}/best_{side}/{wid}.npz")
tab = pd.read_parquet(f"{S}/best_{side}_table.parquet", columns=["id", "ya", "k", "f"], filters=[("id", "==", wid)])
if wi < 0: wi = len(ws) // 2
w = ws[wi]; st = store.open_store(wid)
y0 = w["ya"]; img = st.crop(y0, y0 + 1600, 0, st.W) if hasattr(st, "crop") else st.rows(y0, min(st.H, y0 + 1600))
im = Image.fromarray(np.asarray(img)[:, :, :3].astype(np.uint8)); dr = ImageDraw.Draw(im)
fk = tab[tab.ya == y0].set_index("k").f
for k in range(len(w["prob"])):
    lo, hi = w["lo"][k].astype(float), w["hi"][k].astype(float); ok = lo >= 0
    f = float(fk.get(k, np.nan)); col = (0, 170, 0) if f >= 0.35 else (230, 0, 0)
    rows = np.flatnonzero(ok)
    pts = [(float(2 * (lo[r] + hi[r]) / 2 + 1), float(2 * r + 1)) for r in rows]
    for a, b in zip(pts[:-1], pts[1:]):
        if b[1] - a[1] <= 8: dr.line([a, b], fill=col, width=3)
    if len(pts): dr.text((pts[len(pts) // 2][0] + 4, pts[len(pts) // 2][1]), f"{f:.2f}", fill=col)
im = im.resize((im.width // 2, im.height // 2)); im.save(out)
print(wid, side, "window", wi, "of", len(ws), "ya", y0, "candidates", len(w["prob"]), "f:", np.round(fk.sort_values(ascending=False).values, 2).tolist())
