import sys, json, math; sys.path.insert(0, "/workspace/scratch/fx"); W = sys.argv[1]; SPEC = json.loads(sys.argv[2]); sys.argv = ["x"]
import numpy as np, fastscore as FS
V, M = FS.V, FS.M; FS.prep(); V.SPEC = SPEC; _, cur, _ = V.build(W); z = np.asarray(M._parse_zone(FS.SOL[W][1]), float); print("zone columns", sorted({(round(a, 1), round(b, 1)) for a, _, b, _ in z})); n = 0
for ci, c in enumerate(cur):
    for p in c:
        q = np.asarray(p, float); s, _ = M._sample_curve([q]); ins = np.zeros(len(s), bool)
        for x0, y0, x1, y1 in z: ins |= (s[:, 0] >= x0) & (s[:, 0] <= x1) & (s[:, 1] >= y0) & (s[:, 1] <= y1)
        e = np.flatnonzero(np.diff(np.r_[0, ins.astype(int), 0]))
        for a, b in zip(e[::2], e[1::2]):
            xs = s[a:b, 0]
            if b - a >= 50 and xs.min() > 1100 and q[:, 0].min() < 1112 and q[:, 0].max() < 1150:
                n += 1
                if n <= 14: print(f"curve {ci}: run {b - a} px, x {xs.min():.1f}-{xs.max():.1f}, y {s[a:b, 1].min():.1f}-{s[a:b, 1].max():.1f}; piece of {len(q)} points, x {q[:, 0].min():.1f}-{q[:, 0].max():.1f}, y {q[:, 1].min():.1f}-{q[:, 1].max():.1f}, horizontal {np.ptp(q[:, 1]) < .5}")
print("runs that count:", n)
