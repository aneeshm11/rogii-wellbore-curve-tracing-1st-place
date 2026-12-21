"""CPU: sanity comparison of two submission files (same wells): curves per well, points per well, how many wells differ."""
import sys, json, zipfile, io
import numpy as np, pandas as pd
def load(p):
    with zipfile.ZipFile(p) as z:
        with z.open(z.namelist()[0]) as f:
            d = pd.read_csv(f, dtype={"id": str})
    out = {}
    for r in d.itertuples():
        c = json.loads(r.curves)
        n = len(c); pts = 0; xs = []
        for cu in c:
            parts = cu if (len(cu) and isinstance(cu[0][0], (list, tuple))) else [cu]
            for a in parts:
                a = np.asarray(a, float); pts += len(a)
                if len(a): xs.append(a[:, 0].mean())
        out[r.id] = (n, pts, float(np.mean(xs)) if xs else np.nan)
    return out
a = load(sys.argv[1]); b = load(sys.argv[2]); ids = sorted(set(a) & set(b))
na = np.array([a[i][0] for i in ids]); nb = np.array([b[i][0] for i in ids]); pa = np.array([a[i][1] for i in ids]); pb = np.array([b[i][1] for i in ids])
print(f"{len(ids)} wells | curves per well: {na.mean():.2f} vs {nb.mean():.2f} | vertices per well: {pa.mean():.0f} vs {pb.mean():.0f}")
print(f"wells with the same number of curves: {(na == nb).mean():.1%} | differ by 1: {(np.abs(na - nb) == 1).mean():.1%} | by >= 2: {(np.abs(na - nb) >= 2).mean():.1%} | empty wells: {(na == 0).sum()} vs {(nb == 0).sum()}")
print(f"relative change of vertices per well: median {np.median(np.abs(pb - pa) / np.maximum(pa, 1)):.3f}, 90th percentile {np.quantile(np.abs(pb - pa) / np.maximum(pa, 1), 0.9):.3f}")
