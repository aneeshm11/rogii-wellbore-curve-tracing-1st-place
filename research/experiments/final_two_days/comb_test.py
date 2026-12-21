import sys; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); sys.argv = ["x"]
import numpy as np, alt_var as A
M = A.L.official(); rng = np.random.default_rng(1); bad = 0
for t in range(400):
    n = 1600; y = np.arange(n, dtype=float); x = 1000 + 60 * np.sin(y / rng.uniform(8, 90)) + np.cumsum(rng.normal(0, 1.2, n)); x = np.minimum(x, 1139 - rng.uniform(0, 3)); x -= max(0, 0)
    x = np.where(rng.random() < .5, np.minimum(x + 90, 1138.0), x); q = np.column_stack([x, y]); ext = x.max(); cut = ext - 26; c = A.comb_x([q], -1e9, cut - 4, tb=ext - 2.5); zr = np.array([[ext - 25.0 - 4 * rng.random(), 0.0, ext + 500, 1600.0]]); zo = np.array([[500.0, 0.0, ext + 2, 1600.0]])
    far = M._prepare_sampled([M._Sampled(*M._sample_curve(c))], zr); own = M._prepare_sampled([M._Sampled(*M._sample_curve(c))], zo); gt = M._prepare_sampled([M._Sampled(*M._sample_curve([q]))], zo); f = M._pair_f(own, gt); pr = np.isfinite(gt.tree.query(own.pts, distance_upper_bound=4 + 1e-9)[0]).mean(); rc = np.isfinite(own.tree.query(gt.pts, distance_upper_bound=4 + 1e-9)[0]).mean()
    if t < 6 or far is not None: print(t, "in the neighbour's zone:", None if far is None else len(far.pts), "| own zone: precision", round(float(pr), 4), "recall", round(float(rc), 4), "pieces", len(c), "share beyond the border", round(float((x > cut).mean()), 3))
    bad += far is not None
print("cases still counted in the neighbour's zone:", bad, "of 400")
