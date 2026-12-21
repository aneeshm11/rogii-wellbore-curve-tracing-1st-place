"""Picture of one held-out bundle crop: scan | annotation | production candidates | specialist strands (each strand its own colour),
sideways x4, rows r0..r0+nrows.   python viz_rib.py <eval parquet> <specialist dir> <rank> <r0> <nrows> <out.png>"""
import sys, os
sys.path.insert(0, "/workspace/rogii/work")
import numpy as np, pandas as pd
from PIL import Image
from lib import data, infer, store
ev = pd.read_parquet(sys.argv[1]); SP = sys.argv[2]; rank = int(sys.argv[3]); r0 = int(sys.argv[4]); nr = int(sys.argv[5]); out = sys.argv[6]
C = pd.read_parquet("/workspace/scratch/bundle/crops.parquet")
ev = ev[ev.strands >= 6].copy(); ev["b"] = ev.base_sumF / ev.strands; ev["s"] = ev.sp_sumF / ev.strands; ev = ev.sort_values("b").reset_index(drop=True)
e = ev.iloc[rank]; r = C[(C.id == e.id) & (C.ya == e.ya) & (C.x0 == e.x0)].iloc[0]
print("crop", e.id, int(e.ya), int(e.x0), int(e.x1), "| strands", int(e.strands), "| production sumF/strands %.3f | specialist %.3f" % (e.b, e.s))
Z = int(os.environ.get('ZX', 8)); ZY = int(os.environ.get('ZY', 4)); PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (0, 160, 160), (240, 50, 230), (128, 128, 0), (170, 110, 40), (0, 0, 128), (128, 0, 0), (100, 100, 100)]
with store.open_store(e.id) as st:
    img = st.crop(int(e.ya) + r0, int(e.ya) + r0 + nr, int(e.x0), int(e.x1))
big = np.repeat(np.repeat(img, Z, axis=1), ZY, axis=0); H, W = big.shape[:2]
def panel(xs_list):                                   # xs_list: list of (rows (scan row offsets within the window), x scan)
    p = np.full_like(big, 255)
    for i, (rows, xs) in enumerate(xs_list):
        col = PALETTE[i % len(PALETTE)]
        for y, x in zip(rows, xs):
            yy = int((y - r0) * ZY); xx = int(round((x - e.x0 + 0.5) * Z))
            if 0 <= yy < H - 2 * ZY and 1 <= xx < W - 1: p[yy:yy + 2 * ZY, xx - 1:xx + 2] = col
    return p
ann = data.Ann(e.id); lohi, z, ids = ann.crop(int(e.ya), int(e.ya) + 1600, 0, 100000, min_rows=4)
sel = [k for k, i in enumerate(ids) if int(i) in set(r.gids)]; G = []
for k in sel:
    ok = lohi[k, :, 1] >= lohi[k, :, 0]; rows = np.flatnonzero(ok); rows = rows[(rows >= r0) & (rows < r0 + nr)]; G.append((rows, (lohi[k, rows, 0] + lohi[k, rows, 1]) / 2))
w = {x["ya"]: x for x in infer.load_dump(f"/workspace/rogii/work/runs/d10_cst/pred_fvall/{e.id}.npz")}[int(e.ya)]
lo = w["lo"].astype(np.float32); hi = w["hi"].astype(np.float32); pp = lo >= 0; px = lo + hi + 0.5; inx = pp & (px >= e.x0 - 8) & (px <= e.x1 + 8)
Bc = []
for i in np.flatnonzero((inx.sum(1) >= 50) & (w["prob"] >= 0.3)):
    rr = np.flatnonzero(inx[i]); rows = rr * 2; m = (rows >= r0) & (rows < r0 + nr); Bc.append((rows[m], px[i, rr][m]))
f = f"{SP}/{e.id}/{int(e.ya)}_{int(e.x0)}_{int(e.x1)}.npz"; f = f if os.path.exists(f) else f"{SP}/{e.id}/{int(e.ya)}_{int(e.x0)}.npz"
d = np.load(f); lo = d["lo"].astype(np.float32); hi = d["hi"].astype(np.float32); pp = lo >= 0; px = float(d["cx0"]) + (lo + hi + 1.0) / float(d["zoom"]) - 0.5; inx = pp & (px >= e.x0 - 8) & (px <= e.x1 + 8)
Sc = []
for i in np.flatnonzero((inx.sum(1) >= 50) & (d["prob"] >= 0.3)):
    rr = np.flatnonzero(inx[i]); rows = rr * 2; m = (rows >= r0) & (rows < r0 + nr); Sc.append((rows[m], px[i, rr][m]))
sep = np.full((H, 6, 3), 0, np.uint8); x_a = int(os.environ.get('XA', 0)) * Z; x_b = int(os.environ.get('XB', 10 ** 6)) * Z
Image.fromarray(np.concatenate([big[:, x_a:x_b], sep, panel(G)[:, x_a:x_b], sep, panel(Bc)[:, x_a:x_b], sep, panel(Sc)[:, x_a:x_b]], 1)).save(out)
print("panels: scan | annotation (%d strands) | production (%d candidates, prob >= 0.3) | specialist (%d)" % (len(G), len(Bc), len(Sc)), "| size", (H, 4 * W + 18))
