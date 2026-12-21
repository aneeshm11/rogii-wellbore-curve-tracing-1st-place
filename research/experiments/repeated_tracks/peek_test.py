import sys; sys.path.insert(0, "/workspace/rogii/work"); sys.path.insert(0, "/workspace/scratch/diag/L1_metric")
import numpy as np, pandas as pd
from lib import infer
S = "/workspace/scratch/fs/s52a_1_t/mtest/d"
T = pd.read_parquet(f"{S}/fused.parquet", columns=["id", "ya", "k", "f"])
P = pd.read_parquet("/workspace/scratch/dup/period_test.parquet").set_index("id")
for wid in sys.argv[1:]:
    km = {(int(a), int(b)): float(c) for a, b, c in T[T.id == wid][["ya", "k", "f"]].values}
    ws = infer.load_dump(f"{S}/{wid}.npz")
    print(f"=== {wid} W {int(P.loc[wid].W)} period {int(P.loc[wid].best_p)} rep {P.loc[wid].rep:.2f} | windows {len(ws)}")
    for wi in (len(ws) // 4, len(ws) // 2, 3 * len(ws) // 4):
        w = ws[wi]; rows = []
        for k in range(len(w["prob"])):
            lo = w["lo"][k]; hi = w["hi"][k]; r = np.flatnonzero(lo >= 0)
            if len(r) < 20:
                continue
            c = lo[r].astype(float) + hi[r]            # centre in px (2 * mean of lo, hi)
            jumps = int((np.abs(np.diff(c)) > 0.5 * P.loc[wid].best_p).sum())
            rows.append((km.get((int(w["ya"]), k), 0.0), len(r), int(2 * lo[r].min()), int(2 * hi[r].max()) + 1, jumps, float(np.median(c))))
        rows.sort(reverse=True)
        print(f"  ya={w['ya']}: " + " | ".join(f"f={a:.2f} rows {n} x {x0}-{x1} jumps {j} med {m:.0f}" for a, n, x0, x1, j, m in rows[:9]))
