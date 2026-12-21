"""VERIFY L4-F3 / F4: the leader's true lead and our private rank odds.
(1) reproduce the analyst's flat-prior numbers for the leader with independent code;
(2) cross-team winner's curse: if all 14 other top-15 teams were EXACTLY as good as us, how often does the best of them show
    a public gap >= 0.55 pt (the leader's), and >= 0.26 (the #2's)?
(3) the same posterior under shrinkage priors on true gaps (N(m0, s0^2)), as any hierarchical model of the board implies;
(4) rank odds with the top 15 teams (the analyst used only the top 7).
All numbers in pt (0.01 of the score). Board = latest snapshot (verify/v3_lb.log)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(2026)
M = 200000
US = 90.70


def sel(N, sd_div, spread, size):
    """excess of the selected file's public score over its own true score (max of N; true scores spread U[best-spread, best])."""
    tau = sd_div / np.sqrt(600)
    T = -spread * rng.random((size, N)); T[:, 0] = 0
    Pb = T + tau * rng.standard_normal((size, N)); k = Pb.argmax(1)
    return Pb[np.arange(size), k] - T[np.arange(size), k]


# rank-ordered latest board without us; (public, N_eff, sd_div) -- #1..#7 as the analyst's base scenarios, #8..#16 N_eff 8 sd 3.4
teams = [("#1", 91.25, 6, 3.4), ("#2", 90.96, 16, 3.4), ("#4", 90.68, 7, 3.4), ("#5", 90.61, 10, 1.4), ("#6", 90.52, 5, 1.4),
         ("#7", 90.51, 14, 3.4), ("#8", 90.46, 8, 3.4), ("#9", 90.42, 11, 3.4), ("#10", 90.41, 3, 3.4), ("#11", 90.33, 3, 3.4),
         ("#12", 90.31, 3, 3.4), ("#13", 90.29, 6, 1.4), ("#14", 90.23, 9, 3.4), ("#15", 90.12, 10, 3.4), ("#16", 89.95, 6, 3.4)]
gaps = np.array([p - US for _, p, _, _ in teams]); K = len(teams)
print("public gaps to us (pt):", dict(zip([t[0] for t in teams], gaps.round(2))), " mean of top-15 others", round(gaps[:14].mean(), 3))
for sd_team in (4.0, 5.4, 7.0):
    s_pub = sd_team / np.sqrt(600); s_prv = sd_team / np.sqrt(1400)     # per-team component; pairwise = sqrt(2) x
    a_us = rng.standard_normal(M) * s_pub; ap_us = rng.standard_normal(M) * s_prv
    sel_us = sel(6, 1.0, 0.2, M)
    S = np.column_stack([sel(N, sd, 0.2, M) for _, _, N, sd in teams])
    A = rng.standard_normal((M, K)) * s_pub; AP = rng.standard_normal((M, K)) * s_prv
    U = rng.standard_normal((M, K)) * np.array([sd for _, _, _, sd in teams])[None, :] / np.sqrt(1400); u_us = rng.standard_normal(M) * 1.0 / np.sqrt(1400)
    # (2) null: all true gaps 0 -> public gaps
    G0 = S - sel_us[:, None] + A - a_us[:, None]
    mx = G0[:, :14].max(1)
    print(f"\nSD_team {sd_team}: NULL all 14 others = us: P(best other's public gap >= 0.55) = {(mx >= 0.55).mean():.3f}; >= 0.26: {(mx >= 0.26).mean():.3f}; "
          f"E[best gap] {mx.mean():+.3f}; P(#1-like team alone >= 0.55) = {(G0[:, 0] >= 0.55).mean():.3f}")
    # flat prior: T = g - (S - sel_us) - (A - a_us)
    Tf = gaps[None, :] - (S - sel_us[:, None]) - (A - a_us[:, None])
    for lab, m0, s0 in (("flat", None, None), ("N(0,0.5)", 0.0, 0.5), ("N(0,0.3)", 0.0, 0.3), ("N(-0.2,0.5)", -0.2, 0.5), ("N(-0.2,0.3)", -0.2, 0.3)):
        if m0 is None:
            T = Tf
        else:
            L = Tf.mean(0); v = Tf.var(0); k = s0 ** 2 / (s0 ** 2 + v)
            T = (m0 + k * (L - m0))[None, :] + np.sqrt(k)[None, :] * (Tf - L[None, :])
        Q = T + AP - ap_us[:, None] + U - u_us[:, None]          # private gaps (+ selected files' own private noise)
        above = (Q > 0).sum(1); above7 = (Q[:, :6] > 0).sum(1)
        print(f"  prior {lab:12s}: leader true lead {T[:, 0].mean():+.3f} (sd {T[:, 0].std():.3f}), P(true>0) {(T[:, 0] > 0).mean():.3f}, "
              f"P(leader ahead on private) {(Q[:, 0] > 0).mean():.3f} | #2 lead {T[:, 1].mean():+.3f}, P(priv ahead) {(Q[:, 1] > 0).mean():.3f} || "
              f"top-7 view: P(top3) {(above7 <= 2).mean():.3f} E[rank] {1 + above7.mean():.2f} | top-16 view: P(top3) {(above <= 2).mean():.3f} "
              f"P(1st) {(above == 0).mean():.3f} E[rank] {1 + above.mean():.2f}")
        if lab in ("flat", "N(0,0.5)") and sd_team == 5.4:
            for add in (0.2, 0.4, 0.6, 0.8):
                a = ((Q - add) > 0).sum(1)
                print(f"      true gain +{add:.1f}: P(1st) {(a == 0).mean():.3f} P(top3) {(a <= 2).mean():.3f} E[rank] {1 + a.mean():.2f}")
