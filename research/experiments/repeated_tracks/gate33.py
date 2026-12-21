"""gate of the single-copy run on the 33 new scans (one model: x09): g = best two-copy probability of the same curve folded modulo P.  Writes tables gated at several strengths."""
import sys, os; os.environ["RF_REP2"] = "0.7"; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd, repfix
src = open("/workspace/scratch/dup/gate.py").read(); i = src.index("def load("); j = src.index("t = pd.read_parquet("); exec(src[i:j])
REP = repfix.load(); X = "/workspace/scratch/fx"; Z = "/workspace/scratch/fs/x09_fmask"; R = "/workspace/rogii/work/runs/x09_s301"; t = pd.read_parquet(f"{X}/km_x09_fmask.parquet"); rows = []
for wid, g in t.groupby("id"):
    info = REP[wid]; P, xo = info["P"], info["x_off"]; single = load(f"{Z}/{wid}.npz"); p = f"{R}/pred_fx0/{wid}.npz"; two = load(p if os.path.exists(p) else f"{R}/pred_fx1/{wid}.npz")
    for r in g.itertuples():
        prob, lo, hi = single[int(r.ya)]; k = int(r.k); c = centre(lo[k], hi[k]); ok = np.isfinite(c); nrow = int(ok.sum()); best = 0.0
        if nrow >= 4 and int(r.ya) in two:
            p2, l2, h2 = two[int(r.ya)]
            if len(p2):
                cf = (c - xo) % P; c2 = centre(l2, h2); n_r = min(c2.shape[1], len(c)); both = np.isfinite(c2[:, :n_r]) & ok[None, :n_r]; d = np.abs(((c2[:, :n_r] - xo) % P) - cf[None, :n_r]); d = np.minimum(d, P - d); nb = both.sum(1); hit = ((d <= 6) & both).sum(1); match = (nb >= .5 * nrow) & (hit >= .6 * np.maximum(nb, 1))
                if match.any(): best = float(p2[match].max())
        rows.append((wid, int(r.ya), k, best))
g = pd.DataFrame(rows, columns=["id", "ya", "k", "g"]); g.to_parquet(f"{X}/gate33.parquet"); t = t.merge(g, on=["id", "ya", "k"], how="left"); t["g"] = t.g.fillna(0.); tau = .35; print(len(t), "candidates", t.id.nunique(), "wells | kept", int((t.f >= tau).sum()), "| kept with g < .1 / .3 / .5:", [int(((t.f >= tau) & (t.g < q)).sum()) for q in (.1, .3, .5)])
for gm in (.1, .2, .3, .5):
    u = t.copy(); f0 = t.f.values.copy(); f = f0.copy(); f[(f0 >= tau) & (t.g.values < gm)] = 0.; n = 0
    for _, idx in u.groupby(["id", "ya"]).groups.items():
        idx = np.asarray(idx)
        if (f[idx] >= tau).any() or not (f0[idx] >= .05).any(): continue
        f[idx[np.lexsort((f0[idx], t.g.values[idx]))[-1]]] = tau + .01; n += 1
    u["f"] = f; u.drop(columns=["g"]).to_parquet(f"{X}/km_x09_fmask_g{int(gm * 100)}.parquet"); print("gate", gm, "kept", int((f >= tau).sum()), "refilled windows", n)
