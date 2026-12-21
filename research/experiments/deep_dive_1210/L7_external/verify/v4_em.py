"""Verify L7-F2 (Saerens EM label-shift per well / per (well, track)).
(a) independent regeneration of the analyst's adjusted columns (must match m2_em_table.parquet);
(b) label-based check on counted labelled rows: wrong decisions at 0.35 and log-loss, f vs adjusted (cheap, no decoder);
(c) robustness: alternative 'training prior' pi0 (counted-row paired rate 0.759; per-mode all-row mean) and a MAP-EM
    with a Beta prior (pseudo-count 20 candidates) instead of a linear blend - are any of them better than f?"""
import numpy as np, pandas as pd
from sklearn.metrics import log_loss
V = pd.read_parquet("/workspace/scratch/diag/shared/best_val_table.parquet", columns=["id", "ya", "k", "f", "trk", "counted", "paired", "mode_id"])
A = pd.read_parquet("/workspace/scratch/diag/L7_external/m2_em_table.parquet")
def em(p, pi0, a0=0.0, it=500):
    p = np.clip(p, 1e-6, 1 - 1e-6); pi = pi0; n = len(p)
    for _ in range(it):
        q = (pi / pi0) * p / ((pi / pi0) * p + ((1 - pi) / (1 - pi0)) * (1 - p))
        pn = (q.sum() + a0 * pi0) / (n + a0)          # a0 = 0: plain Saerens EM; a0 > 0: MAP with Beta prior centred at pi0
        if abs(pn - pi) < 1e-9: break
        pi = pn
    return pi
def adjust(p, pi0, pi):
    p = np.clip(p, 1e-6, 1 - 1e-6); a = (pi / pi0) * p; b = ((1 - pi) / (1 - pi0)) * (1 - p); return a / (a + b)
pi_tr = float(V.f.mean())
pis = V.groupby("id")["f"].apply(lambda s: em(s.values, pi_tr)); pr = V.id.map(pis).values
mine = adjust(V.f.values, pi_tr, 0.25 * pr + 0.75 * pi_tr)
print("(a) max |mine - analyst em_w_0p25| = %.2e ; EM prior quantiles %s" % (np.abs(mine - A["em_w_0p25"].values).max(), np.round(np.quantile(pis, [.05, .25, .5, .75, .95]), 3)))
L = (V.counted == 1) & V.paired.notna(); y = V.paired[L].values.astype(int)
def rep(nm, q):
    q = np.asarray(q)[L.values]; wrong = int(((q >= .35) != (y == 1)).sum())
    print(f"   {nm:42s} wrong decisions {wrong:5d} | log-loss {log_loss(y, np.clip(q, 1e-6, 1 - 1e-6)):.5f}")
print("(b) counted labelled rows n=%d" % L.sum())
rep("f (base)", V.f.values)
for c in A.columns[4:]: rep("analyst " + c, A[c].values)
print("(c) robustness variants (per well):")
pi_c = float(V.loc[L, "paired"].mean())
for nm, pi0 in (("pi0 = counted paired rate %.3f" % pi_c, pi_c),):
    p2 = V.groupby("id")["f"].apply(lambda s: em(s.values, pi0)); r2 = V.id.map(p2).values
    for lam in (0.25, 1.0): rep(f"{nm}, blend {lam}", adjust(V.f.values, pi0, lam * r2 + (1 - lam) * pi0))
pm = V.groupby("mode_id").f.mean(); pi0r = V.mode_id.map(pm).values
pw = V.groupby("id").apply(lambda g: em(g.f.values, float(pm[g.mode_id.iloc[0]]))); rw_ = V.id.map(pw).values
for lam in (0.25, 1.0): rep(f"pi0 per mode, blend {lam}", adjust(V.f.values, pi0r, lam * rw_ + (1 - lam) * pi0r))
for a0 in (20, 100):
    pmap = V.groupby("id")["f"].apply(lambda s: em(s.values, pi_tr, a0=a0)); rm = V.id.map(pmap).values
    rep(f"MAP-EM Beta prior a0={a0}", adjust(V.f.values, pi_tr, rm))
