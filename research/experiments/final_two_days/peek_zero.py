import sys; sys.path.insert(0, "/workspace/scratch/g1")
import numpy as np, pandas as pd
import variants_g1 as V
L = V.L; M = L.official()
sol = L.sol_b12().set_index("id")
for wid in ["fff8a87b", "fee92755", "f8987ec5", "fb4c2baf", "f2091ad8"]:
    zone = np.asarray(M._parse_zone(sol.loc[wid, "zone"]), float)
    ws = L.windows_of(wid, V.KM[wid])
    print(f"=== {wid} zone x {zone[:, 0].min():.0f}..{zone[:, 2].max():.0f} ({len(zone)} rect) windows {len(ws)}")
    for wi in (len(ws) // 3, 2 * len(ws) // 3):
        w = ws[wi]; p = w["prob"]; raw = w.get("prob_raw", None)
        rows = []
        for k in range(len(p)):
            lo = w["lo"][k]; hi = w["hi"][k]; r = np.flatnonzero(lo >= 0)
            if len(r) < 20:
                continue
            x0, x1 = 2 * lo[r].min(), 2 * hi[r].max() + 1
            inz = any((x1 >= z[0]) and (x0 <= z[2]) for z in zone)
            rows.append((float(p[k]), k, len(r), int(x0), int(x1), inz))
        rows.sort(reverse=True)
        print(f"  window ya={w['ya']}: " + " | ".join(f"f={a:.3f} rows {n} x {x0}-{x1}{' ZONE' if z else ''}" for a, k, n, x0, x1, z in rows[:14]))
