import sys, os; sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work"); ID = sys.argv[1:]; sys.argv = ["x"]
import numpy as np
import alt_var, build_test as B; V = B.V
for wid in ID:
    ws = V.L.windows_of(wid, V.KM[wid]); w = ws[len(ws) // 2]; f = w["prob"]; print(wid, "windows", len(ws), "window", w["ya"], "candidates", len(f))
    for k in np.argsort(-f)[:9]:
        r = w["lo"][k] >= 0; lo, hi = 2 * w["lo"][k][r].astype(float), 2 * w["hi"][k][r].astype(float) + 1; print(f"    f {f[k]:.3f} rows {int(r.sum())} x {np.quantile(lo, .02):.0f}-{np.quantile(hi, .98):.0f} median run {np.median(hi - lo):.0f} px, wide rows (> 24 px) {float((hi - lo > 24).mean()):.2f}")
