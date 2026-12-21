"""VERIFY L2-F9 'best of 66 inflates by at most 0.03 pt': ESTIMATED sensitivity with a Gaussian model.
N versions; true scores mu_i ~ N(0, s_mu); public reading = mu_i + e_i, e_i ~ N(0, s_e) (version-specific part of the 300-well
draw; s_e = SD of a version's per-well deviation from the team mean / sqrt(300)). Inflation = E[e_b], b = argmax reading."""
import numpy as np
rng = np.random.default_rng(0)
print("s_mu(pt) s_e(pt)  N   inflation(pt)")
for s_mu in (0.05, 0.15, 0.3):
    for sd_well in (0.02, 0.03, 0.05, 0.07):
        s_e = sd_well / np.sqrt(300) * 100
        for N in (15, 66):
            mu = rng.normal(0, s_mu, (20000, N)); e = rng.normal(0, s_e, (20000, N))
            b = np.argmax(mu + e, 1); infl = e[np.arange(20000), b].mean()
            print(f"{s_mu:7.2f} {s_e:7.2f} {N:3d}   {infl:+.3f}   (per-well dev SD {sd_well})")
