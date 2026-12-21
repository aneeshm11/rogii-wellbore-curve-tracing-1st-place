import sys; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); W = sys.argv[1]; sys.argv = ["x"]
import numpy as np, build_test as B; V = B.V; L = V.L
for w in L.windows_of(W, V.KM[W]):
    print("window", w["ya"], "scores", np.round(np.sort(w["prob"])[::-1][:8], 3))
    for k in np.flatnonzero(w["prob"] >= .35):
        lo, hi = w["lo"][k].astype(float), w["hi"][k].astype(float); r = np.flatnonzero(lo >= 0); l, h = 2 * lo[r] + 1, 2 * hi[r] + 1; d = np.maximum(0, np.maximum(l[1:] - h[:-1], l[:-1] - h[1:])); j = np.flatnonzero(d > 64); print("curve", k, "rows", len(r), "jumps > 64:", len(j), "wide rows:", int((h - l > 40).sum()))
        for q in (j[:14] if len(j) else np.flatnonzero(h - l > 40)[:14]): print("   row", r[q], "x", l[q], h[q], "-> row", r[q + 1], "x", l[q + 1], h[q + 1])
