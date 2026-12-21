"""half of every strip's p is replaced by the mean p of the same track edge over the well (same side, cut positions within 8 px chain, weighted by strip length).   edge_pool_files.py <table dir> <p dir> <out dir>"""
import sys, os, numpy as np
TAB, PD, OUT = sys.argv[1:4]; os.makedirs(OUT, exist_ok=True); src = open("/workspace/scratch/fx/strip_tab5.py").read(); i0 = src.index("COLS = ["); ns = {}; exec(src[i0:src.index("]", i0) + 1], ns); C_ = [ns["COLS"].index(c) for c in ("range", "slen", "room")]; n = 0
for f in sorted(x for x in os.listdir(TAB) if x.endswith(".npz")):
    d = np.load(f"{TAB}/{f}"); Z, m = d["X"], d["m"]; k = (Z[:, C_[0]] >= 104) & (Z[:, C_[1]] >= 40) & (Z[:, C_[2]] >= 30); Z, m = Z[k], m[k]; q = np.load(f"{PD}/{f[:-4]}.npy"); assert len(q) == len(m), f; p = q[:, 4].copy(); s = Z[:, C_[1]]
    for side in (0, 1):
        a = np.flatnonzero(m[:, 2] == side)
        if len(a) == 0: continue
        o = a[np.argsort(m[a, 3])]; g = np.concatenate([[0], np.cumsum(np.diff(m[o, 3]) > 8)])
        for j in np.unique(g): r = o[g == j]; p[r] = .5 * q[r, 4] + .5 * (q[r, 4] * s[r]).sum() / s[r].sum()
    q[:, 4] = p; np.save(f"{OUT}/{f[:-4]}.npy", q); n += 1
print(n, "wells pooled")
