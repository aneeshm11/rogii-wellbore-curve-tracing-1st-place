"""L7 / M2: transductive label-shift adjustment (Saerens et al. 2002 EM) of the fused out-of-fold score f, per WELL and per
(WELL, TRACK), on the 415 held-out wells. No labels are used to build the adjusted scores (only f of the well's own
candidates), so the same transform is legal on test. Writes a table with id, ya, k and the adjusted columns for dec_eval."""
import os, numpy as np, pandas as pd
V = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "ya", "k", "f", "trk", "counted", "paired"])
pi_tr = float(V.f.mean())
print("global mean f (all rows) %.4f ; counted rows %.4f ; paired rate counted %.4f" % (pi_tr, V[V.counted == 1].f.mean(), V[(V.counted == 1)].paired.mean()))

def em(p, pi0, it=300):
    p = np.clip(p, 1e-6, 1 - 1e-6); pi = pi0
    for _ in range(it):
        a = (pi / pi0) * p; b = ((1 - pi) / (1 - pi0)) * (1 - p); q = a / (a + b); pn = q.mean()
        if abs(pn - pi) < 1e-8: break
        pi = pn
    return pi

def adjust(p, pi0, pi):
    p = np.clip(p, 1e-6, 1 - 1e-6); a = (pi / pi0) * p; b = ((1 - pi) / (1 - pi0)) * (1 - p); return a / (a + b)

out = V[["id", "ya", "k", "f"]].copy()
for key, name in ((["id"], "w"), (["id", "trk"], "wt")):
    pis = V.groupby(key)["f"].apply(lambda s: em(s.values, pi_tr))
    pi_row = V.set_index(key).index.map(pis).values.astype(float)
    for lam in (1.0, 0.5, 0.25):
        pi_mix = lam * pi_row + (1 - lam) * pi_tr
        out[f"em_{name}_{lam}"] = adjust(V.f.values, pi_tr, pi_mix)
    print(name, "EM prior quantiles", np.round(np.quantile(pis.values, [0.05, 0.25, 0.5, 0.75, 0.95]), 3))
for c in out.columns[4:]:
    ch = ((out[c] >= .35) != (out.f >= .35))
    print(f"{c:12s} decisions changed {ch.sum():6d} rows ({ch.mean():.4f}); among counted {(ch & (V.counted == 1)).sum()}")
out.to_parquet("/workspace/scratch/diag/L7_external/m2_em_table.parquet")
