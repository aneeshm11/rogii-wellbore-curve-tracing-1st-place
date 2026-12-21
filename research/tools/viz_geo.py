"""CPU: where do matched pairs disagree?  python tools/viz_geo.py <pred_dir> <table> <col> <tau> <well> <ya> [zoom rows] [scale]
Faded scan + annotated points (blue; red where farther than 4 px from every kept prediction) + kept predictions
(green; orange where farther than 4 px from every annotated curve). Writes the full window and a zoom on the worst 400 rows."""
import os, sys
import numpy as np, pandas as pd, cv2
from scipy.spatial import cKDTree
sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/rogii/work/tools")
from lib import mt, infer, imio, store
import stage2
pred, tab, col, tau, wid, ya = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5], int(sys.argv[6])
zr = int(sys.argv[7]) if len(sys.argv) > 7 else 400
sc = float(sys.argv[8]) if len(sys.argv) > 8 else 1.0
m = mt.M()
d = pd.read_parquet(tab, columns=["id", "ya", "k", col]); d = d[(d.id == wid) & (d.ya == ya)]
w = {w_["ya"]: w_ for w_ in infer.load_dump(f"{pred}/{wid}.npz")}[ya]
curves, zone = imio.load_ann(wid); zone = np.asarray(zone, float)
zc = dict((int(a), b) for a, b in mt.windows(zone))[ya]
G = m._Parts(mt.to_arrays(curves)).window(zc)
gp = np.concatenate([c.pts for c in G])
pp = []
for r in d.itertuples():
    if getattr(r, col) < tau: continue
    parts = stage2.decode(w, int(r.k))
    arr = mt.to_arrays([parts]) if parts else None
    if not arr: continue
    c = m._prepare_sampled([m._Sampled(*m._sample_curve(arr[0]))], zc)
    if c is not None: pp.append(c.pts)
pp = np.concatenate(pp) if pp else np.zeros((0, 2))
dg = cKDTree(pp).query(gp, distance_upper_bound=4.0 + 1e-9)[0] if len(pp) else np.full(len(gp), np.inf)
dp = cKDTree(gp).query(pp, distance_upper_bound=4.0 + 1e-9)[0] if len(pp) else np.zeros(0)
st = store.open_store(wid); img = st.crop(ya, min(st.H, ya + 1600), 0, st.W); st.close()
o = (255 - (255 - img.astype(np.float32)) * 0.35).astype(np.uint8)
def put(pts, colr, rad=0):
    x = np.clip(np.rint(pts[:, 0]).astype(int), 0, o.shape[1] - 1); y = np.clip(np.rint(pts[:, 1] - ya).astype(int), 0, o.shape[0] - 1)
    for dx in range(-rad, rad + 1):
        for dy in range(-rad, rad + 1):
            o[np.clip(y + dy, 0, o.shape[0] - 1), np.clip(x + dx, 0, o.shape[1] - 1)] = colr
put(pp[np.isfinite(dp)], (0, 170, 0)); put(gp[np.isfinite(dg)], (0, 0, 255))
put(pp[~np.isfinite(dp)], (255, 140, 0), 1); put(gp[~np.isfinite(dg)], (255, 0, 0), 1)
miss = ~np.isfinite(dg); fal = ~np.isfinite(dp)
print(f"{wid} {ya}: annotated px {len(gp)} missed {miss.mean():.3f} | predicted px {len(pp)} false {fal.mean() if len(pp) else 0:.3f} | curves annotated {len(G)}")
# worst zoom: densest band of errors
yb = np.concatenate([gp[miss][:, 1], pp[fal][:, 1]]) - ya
out = f"/workspace/scratch/viz/geo_{wid}_{ya}"
if len(yb):
    h = np.bincount(np.clip(yb.astype(int), 0, 1599), minlength=1600); cs = np.concatenate([[0], np.cumsum(h)])
    a = int(np.argmax(cs[zr:] - cs[:-zr])); xs = np.concatenate([gp[miss][:, 0], pp[fal][:, 0]]); ys = yb
    sel = (ys >= a) & (ys < a + zr)
    xc = int(np.median(xs[sel])) if sel.any() else o.shape[1] // 2
    x0 = max(0, min(o.shape[1] - 900, xc - 450))
    z = o[a:a + zr, x0:x0 + 900]
    z = cv2.resize(z, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(out + "_zoom.png", z[:, :, ::-1]); print("zoom rows", a, a + zr, "x", x0, x0 + 900, "->", out + "_zoom.png")
if sc != 1.0: o = cv2.resize(o, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
cv2.imwrite(out + ".png", o[:, :, ::-1])
