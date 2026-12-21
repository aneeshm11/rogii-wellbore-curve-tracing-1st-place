"""test against held-out: inputs and outputs of the stroke rankers, selectors and joins (flagged repeated-track wells left out of both)."""
import os, sys, json, numpy as np, pandas as pd
from multiprocessing import Pool
X = "/workspace/scratch/fx"; src = open(f"{X}/rk_feat.py").read(); i0 = src.index("NAMES = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); N = ns["NAMES"]; D = "/workspace/scratch/dup"; SK = set(open(f"{D}/wells_test_all.txt").read().split()) | set(open(f"{D}/wells_b12_all.txt").read().split())


def feat(a):
    f, d, p = a; z = np.load(f"{d}/{f}"); g = z["ya"].astype(np.int64) * 1000 + z["k"]; q = np.load(f"{p}/o0/{f[:-4]}.npy"); e = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True]); top = [np.sort(q[x:y])[-max(1, int(np.ceil(.18 * (y - x)))):].mean() for x, y in zip(e[:-1], e[1:])] if len(g) else []
    return np.nanmean(z["X"][:, :31], 0) if len(g) else None, top, len(e) - 1 if len(g) else 0


if __name__ == "__main__":
    out = {}
    for nm, d, p in (("held-out", f"{X}/rk_valB", f"{X}/rk2A"), ("test", f"{X}/rk_testA", f"{X}/rk2A_t")):
        fs = [f for f in sorted(os.listdir(d)) if f.endswith(".npz") and f[:-4] not in SK]
        with Pool(8) as pool: r = pool.map(feat, [(f, d, p) for f in fs], chunksize=8)
        F = np.array([x[0] for x in r if x[0] is not None]); out[nm] = (F, np.concatenate([x[1] for x in r]), sum(x[2] for x in r), len(fs))
    a, b = out["held-out"], out["test"]; sd = a[0].std(0); dz = (b[0].mean(0) - a[0].mean(0)) / np.maximum(sd, 1e-6); se = np.sqrt(1 / len(a[0]) + 1 / len(b[0]))
    print("well means of the ranker inputs, shift test - held-out in held-out SDs (SE %.2f):" % se, {N[i]: round(float(dz[i]), 2) for i in np.argsort(-np.abs(dz))[:12]})
    for nm in out: t = out[nm][1]; print(f"{nm:9s} curves with ranked rows per well {out[nm][2] / out[nm][3]:.0f} | predicted hit share of the rows used: mean {t.mean():.4f}, share of curves below 0.95 {np.mean(t < .95):.3f}, below 0.9 {np.mean(t < .9):.3f}")
    for nm, ac, tb, th, nk in (("held-out", "alt_acc", "alt_tab", "th_val", 84415), ("test", "alt_acc_t", "alt_tab_t", "th_test", 187855)):
        n = sum(len(np.load(f"{X}/{ac}/{f}")) for f in os.listdir(f"{X}/{ac}") if f.endswith(".npy") and f[:-4] not in SK); c = 0
        for f in os.listdir(f"{X}/{th}"):
            if f.endswith(".npz") and ".part" not in f and f[:-4] not in SK: z = np.load(f"{X}/{th}/{f}"); c += len(np.unique(z["ya"].astype(np.int64) * 1000 + z["k"]))
        print(f"{nm:9s} filled stretches per kept curve {n / nk:.2f} | curves without sideways rows {c / nk:.3f}")
