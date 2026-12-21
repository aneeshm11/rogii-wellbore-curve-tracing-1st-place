"""Tail of the public gain of group-swap probing (equal-quality independent second pipeline = e01 vs sub15 per-well
differences with random role swap), public/private drawn independently, board rounded to 4 decimals; also with B weaker
by 0.2 pt (shift of B's per-well scores). Question: can 6 (or 60) probes produce the leader's +0.78 pt public jump?"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/rogii/work")
from lib import data
D = "/workspace/scratch/dec/"
W = data.wells_table(); b12 = W[W.part == "b12"].set_index("id")
P = {k: v for k, v in data.TEST_MODE_P.items() if k in set(b12["mode"])}
ids = np.array(sorted(b12.index)); mode = b12.loc[ids, "mode"].values; idx = {m: np.where(mode == m)[0] for m in P}
def ld(t): return pd.read_parquet(D + t + ".parquet")["s"].reindex(ids).values.astype(float)
A = ld("best15_f_0.35"); E = ld("single_e01_0.35"); d0 = E - A
cnt = {"bw": 58, "pal": 55, "rgb": 172, "rgba": 15, "gray": 0}
rng = np.random.default_rng(23)
for shift in (0.0, -0.002):
    for G in (6, 16, 60):
        g = []
        for r in range(4000):
            jp = np.concatenate([rng.choice(idx[m], cnt[m]) for m in ("bw", "pal", "rgb", "rgba")])
            sp = rng.random(300) < 0.5
            a = np.where(sp, E[jp], A[jp]); dp = np.where(sp, -d0[jp], d0[jp]) + shift
            gp = rng.integers(0, G, 300)
            dpub = np.bincount(gp, weights=dp, minlength=G) / 300
            shown = np.round(a.mean() + dpub, 4) - np.round(a.mean(), 4) > 0
            g.append(100 * dpub[shown].sum())
        g = np.array(g)
        print(f"B {'equal' if shift == 0 else 'weaker by 0.2 pt'}, {G:2d} probes: public gain mean {g.mean():+.3f}, p90 {np.percentile(g,90):+.3f}, "
              f"P(>=0.55) {(g>=0.55).mean():.3f}, P(>=0.78) {(g>=0.78).mean():.3f}")
