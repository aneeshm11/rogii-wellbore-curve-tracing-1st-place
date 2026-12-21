"""L2 lens: how much can 'best public score out of N submissions' inflate a public board reading? Proxy: our own
realistic pipeline versions (per-well b12 official scores in /workspace/scratch/dec/, plain mean 0.905-0.9195,
no oracle / in-sample files). 300 test-like wells are drawn (test mode x fam weights) many times; per draw we record the
best public reading among N versions and compare it with the true (test-weighted population) score of that version and
with the best true score."""
import sys, glob, os
import numpy as np, pandas as pd
sys.path.insert(0, "/workspace/scratch/diag/L2_lossmap")
from common import *
v = pd.read_parquet(f"{OUT}/perwell_b12_full2.parquet")
bad = ("oracle", "insample", "true", "zone", "or_", "orc", "gt", "perfect", "best15", "ideal", "cheat", "lab")
S = {}
for f in sorted(glob.glob("/workspace/scratch/dec/*.parquet")):
    nm = os.path.basename(f)[:-8]
    if any(b in nm.lower() for b in bad):
        continue
    s = pd.read_parquet(f).s
    if len(s) != 415 or s.isna().any():
        continue
    if 0.905 <= s.mean() <= 0.9195:
        S[nm] = s.reindex(v.index).values
M = np.array(list(S.values())); names = list(S)
w = v.w_test.values / v.w_test.sum()
true = M @ w
print(f"{len(names)} versions, plain {M.mean(1).min():.4f}-{M.mean(1).max():.4f}; true test-weighted {true.min():.4f}-{true.max():.4f}")
rng = np.random.default_rng(3)
for N in (5, 15, 30, 66):
    infl = []; regret = []
    for r in range(3000):
        sel = rng.choice(len(names), size=min(N, len(names)), replace=False)
        idx = rng.choice(len(w), 300, p=w)
        pub = M[sel][:, idx].mean(1)
        b = int(np.argmax(pub))
        infl.append(pub[b] - true[sel][b]); regret.append(true[sel].max() - true[sel][b])
    infl = np.array(infl) * 100; regret = np.array(regret) * 100
    print(f"N={N:2d}: best public reading - its true score: mean {infl.mean():+.2f} pts (sd {infl.std():.2f}; this mixes the common 300-well draw);"
          f" true-score regret of picking by public {regret.mean():.3f} pts")
# the part of the inflation that is team-specific (relative to the mean of the N versions on the same draw)
for N in (5, 15, 30, 66):
    rel = []
    for r in range(3000):
        sel = rng.choice(len(names), size=min(N, len(names)), replace=False)
        idx = rng.choice(len(w), 300, p=w)
        pub = M[sel][:, idx].mean(1); tr = true[sel]
        b = int(np.argmax(pub))
        rel.append((pub[b] - pub.mean()) - (tr[b] - tr.mean()))
    rel = np.array(rel) * 100
    print(f"N={N:2d}: selection inflation net of the common draw: {rel.mean():+.3f} pts (sd {rel.std():.3f})")
