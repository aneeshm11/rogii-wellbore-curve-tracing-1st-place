import time, numpy as np, torch, sys
sys.path.insert(0, "/workspace/rogii/work")
from lib import data, guard
w = data.wells_table(); tr = w[w.part != "b12"].reset_index(drop=True)
ld = data.make_loader(tr, 1024, 2 * 1024 * 1728, steps=120, workers=8, seed=0)
t0 = time.time(); n = 0; px = 0; ks = []; shapes = {}
for i, b in enumerate(ld):
    n += b["img"].shape[0]; px += b["img"].shape[0] * b["img"].shape[1] * b["img"].shape[2]; ks += b["nk"].tolist()
    shapes[tuple(b["img"].shape[1:3])] = shapes.get(tuple(b["img"].shape[1:3]), 0) + b["img"].shape[0]
    if i == 19: t1 = time.time(); n1 = n
el = time.time() - t1
print(f"{n} samples, steady state {(n - n1) / el:.1f} samples/s, {px / 1e6 / (time.time() - t0):.0f} MP/s, rss tree {guard.tree_rss_gb():.1f} GB")
print("curves per crop: mean %.1f p50 %d p90 %d max %d | zero-curve crops %.3f" % (np.mean(ks), np.median(ks), np.quantile(ks, .9), max(ks), np.mean(np.array(ks) == 0)))
print("samples by crop shape:", dict(sorted(shapes.items())))
modes = tr.set_index("id")["mode"]
