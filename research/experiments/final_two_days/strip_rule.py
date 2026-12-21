"""training-free value of leaving a strip out:  gain = P(own curve not annotated and neighbour track annotated) * 0.5 S  -  P(own annotated) * 0.5 * share of path lost"""
import os, numpy as np
X_ = "/workspace/scratch/fx"; src = open(f"{X_}/strip_tab4.py").read(); i0 = src.index("COLS = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); C = {c: i for i, c in enumerate(ns["COLS"])}
fs = sorted(f for f in os.listdir(f"{X_}/strip_tab4v") if f.endswith(".npz")); D = [np.load(f"{X_}/strip_tab4v/{f}") for f in fs]; X = np.concatenate([d["X"] for d in D]).astype(float); M = np.concatenate([d["m"] for d in D]); W = np.concatenate([np.full(len(d["X"]), i) for i, d in enumerate(D)]); v = np.nan_to_num(M[:, 4])
g = lambda c: X[:, C[c]]
def show(nm, m): q = np.bincount(W[m], v[m], minlength=len(fs)); o = np.sort(q); print(f"  {nm:64s} cut {int(m.sum()):6d} | {q.sum():+.3f} +- {np.sqrt(((q - q.mean()) ** 2).sum()):.3f} | w/o 2 best {q.sum() - o[-2:].sum():+.3f} | {int((q > 1e-4).sum())}/{int((q < -1e-4).sum())}")
ok = np.isfinite(M[:, 4])
from itertools import product
for fa, zb, zi in (("f", "z_bey", "z_in"), ("fw_kept", "zw_bey", "zw_in"), ("fw_own", "zw_bey", "zw_in"), ("f", "zw_bey", "zw_in"), ("fw_kept", "z_bey", "z_in")):
    f, b, i = np.clip(g(fa), 0, 1), np.clip(g(zb), 0, 1), np.clip(g(zi), 0, 1); e = g("e")
    for nm, pn in (("(1-f)*z_beyond", (1 - f) * b), ("(1-z_own)*z_beyond", (1 - i) * b), ("(1-f*z_own)*z_beyond", (1 - f * i) * b), ("min(1-f,1-z_own)*z_beyond", np.minimum(1 - f, 1 - i) * b)):
        pa = 1 - pn / np.maximum(b, 1e-3); net = pn * .465 - pa * .5 * e
        for t in (0.0, .02, .05): show(f"{fa},{zb},{zi}: {nm} net > {t}", net > t) if t in (0.0, .05) else None
for k in ("fe437dcb", "f39b0dc2", "f2c15f2a", "fa96019f"):
    j = fs.index(k + ".npz"); m = (W == j) & (g("side") == 1) if k != "fa96019f" else (W == j); print(k, {c: round(float(np.median(g(c)[m])), 3) for c in ("f", "fw_kept", "z_home", "z_in", "z_bey", "z_strip", "zw_in", "zw_bey", "e", "fw_bey")}, "value", round(float(v[m].sum()), 3))
