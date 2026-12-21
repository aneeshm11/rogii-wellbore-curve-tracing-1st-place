"""local vertical / horizontal shift of the annotation against our curves, chunk by chunk of the annotation.   shiftloc.py <ids file> <out> [chunk] [max shift]"""
import os, sys; os.environ["RF_REP2"] = "0.7"; IDS = open(sys.argv[1]).read().split(); OUT = sys.argv[2]; CH = int(sys.argv[3]) if len(sys.argv) > 3 else 3000; MX = int(sys.argv[4]) if len(sys.argv) > 4 else 20000; sys.path.insert(0, "/workspace/scratch/fx"); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import fastscore as FS
V, M = FS.V, FS.M; Q = 2
def pts(parts):
    o = []
    for p in parts:
        p = np.asarray(p, float)
        if len(p) < 2: continue
        s = M._sample_curve([p]); s = s[0] if isinstance(s, tuple) else s; o.append(s[:, :2])
    return np.concatenate(o) if o else np.zeros((0, 2))
def one(wid):
    c, z = FS.SOL[wid]; cur = M._parse_curves(c, ValueError, "gt"); W_ = V.L.windows_of(wid, V.KM[wid]); P = []
    for w in W_:
        for k in np.flatnonzero(w["prob"] >= .35):
            r = np.flatnonzero(w["lo"][k] >= 0)
            if len(r) < 8: continue
            x = w["lo"][k][r].astype(float) + w["hi"][k][r] + .5; y = w["ya"] + 2. * r + .5; cut = np.flatnonzero(np.diff(r) > 8) + 1; P += [np.stack([a, b], 1) for a, b in zip(np.split(x, cut), np.split(y, cut)) if len(a) >= 4]
    g = pts([p for u in cur for p in u]); p = pts(P)
    if len(g) == 0 or len(p) == 0: return []
    W = int(max(g[:, 0].max(), p[:, 0].max())) // Q + 4; o = []
    for y0 in np.arange(g[:, 1].min() // CH * CH, g[:, 1].max(), CH):
        a = g[(g[:, 1] >= y0) & (g[:, 1] < y0 + CH)]
        if len(a) < 300: continue
        b = p[(p[:, 1] >= y0 - MX) & (p[:, 1] < y0 + CH + MX)]
        if len(b) < 300: continue
        A = np.zeros((CH // Q + 1, W), np.float32); A[((a[:, 1] - y0) / Q).astype(int), np.clip((a[:, 0] / Q).astype(int), 0, W - 1)] = 1; B = np.zeros(((CH + 2 * MX) // Q + 2, W), np.float32); B[((b[:, 1] - y0 + MX) / Q).astype(int), np.clip((b[:, 0] / Q).astype(int), 0, W - 1)] = 1; B = np.maximum(B, np.maximum(np.roll(B, 1, 1), np.roll(B, -1, 1))); n0 = 1 << int(np.ceil(np.log2(B.shape[0] + A.shape[0]))); n1 = 1 << int(np.ceil(np.log2(2 * W)))
        f = np.fft.irfft2(np.conj(np.fft.rfft2(A, (n0, n1))) * np.fft.rfft2(B, (n0, n1)), (n0, n1)); i, j = np.unravel_index(int(np.argmax(f)), f.shape); n = A.sum(); h = f.copy(); h[(np.arange(-60, 61) + i) % n0] = 0; dy = i if i < n0 * 3 // 4 else i - n0
        o.append((wid, int(y0), int(dy * Q - MX), int((j if j < n1 // 2 else j - n1) * Q), float(f[i, j] / n), float(h.max() / n), int(n)))
    return o
if __name__ == "__main__":
    FS.prep(); V.SPEC = {}
    with get_context("fork").Pool(8) as pool: r = pool.map(one, [i for i in IDS if i in V.KM], chunksize=1)
    d = pd.DataFrame([x for q in r for x in q], columns=["id", "y", "dy", "dx", "match", "second", "n"]); d.to_parquet(OUT)
    for w, g in d.groupby("id", sort=False):
        t = g[(g.match >= .45) & (g.match >= 1.25 * g.second)]; print(w, "H", V.L.windows_of(w, V.KM[w])[-1]["ya"] + 1600, "chunks", len(g), "clear", len(t), "|", " ".join(f"{int(a) // 1000}k:{int(b):+d}/{int(c):+d}({m:.2f})" for a, b, c, m in t[["y", "dy", "dx", "match"]].values[:: max(1, len(t) // 12)]))
