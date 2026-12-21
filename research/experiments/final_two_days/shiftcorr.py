"""annotations that do not lie on ink: best 2-D shift (any size) between the annotation and OUR curves (kept candidates), by FFT cross-correlation of coarse rasters.   shiftcorr.py <ids file> <out>"""
import os, sys; os.environ["RF_REP2"] = "0.7"; IDS = open(sys.argv[1]).read().split(); OUT = sys.argv[2]; sys.path.insert(0, "/workspace/scratch/fx"); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import fastscore as FS
V, M = FS.V, FS.M; Q = 4
def ras(parts, H, W):
    a = np.zeros((H // Q + 2, W // Q + 2), np.float32)
    for p in parts:
        p = np.asarray(p, float)
        if len(p) < 2: continue
        s, _ = M._sample_curve([p]) if isinstance(M._sample_curve([p]), tuple) else (M._sample_curve([p]), None); y = np.clip((s[:, 1] / Q).astype(int), 0, a.shape[0] - 1); x = np.clip((s[:, 0] / Q).astype(int), 0, a.shape[1] - 1); a[y, x] = 1
    return a
def one(wid):
    c, z = FS.SOL[wid]; cur = M._parse_curves(c, ValueError, "gt"); zone = np.asarray(M._parse_zone(z), float); W_ = V.L.windows_of(wid, V.KM[wid]); P = []
    for w in W_:
        for k in np.flatnonzero(w["prob"] >= .35):
            r = np.flatnonzero(w["lo"][k] >= 0)
            if len(r) < 8: continue
            x = w["lo"][k][r].astype(float) + w["hi"][k][r] + .5; y = w["ya"] + 2. * r + .5; cut = np.flatnonzero(np.diff(r) > 8) + 1; P += [np.stack([a, b], 1) for a, b in zip(np.split(x, cut), np.split(y, cut)) if len(a) >= 4]
    gp = [np.asarray(p, float) for u in cur for p in u if len(p) >= 2]
    if not P or not gp: return wid, {}
    H = int(max(max(p[:, 1].max() for p in P), max(p[:, 1].max() for p in gp))) + 8; W = int(max(max(p[:, 0].max() for p in P), max(p[:, 0].max() for p in gp))) + 8
    G, B = ras(gp, H, W), ras(P, H, W); ng = G.sum(); B2 = np.maximum(B, np.maximum(np.roll(B, 1, 1), np.roll(B, -1, 1))); n0 = 1 << int(np.ceil(np.log2(2 * G.shape[0]))); n1 = 1 << int(np.ceil(np.log2(2 * G.shape[1]))); f = np.fft.irfft2(np.conj(np.fft.rfft2(G, (n0, n1))) * np.fft.rfft2(B2, (n0, n1)), (n0, n1)); i, j = np.unravel_index(int(np.argmax(f)), f.shape); dy = (i if i < n0 // 2 else i - n0) * Q; dx = (j if j < n1 // 2 else j - n1) * Q
    g = f.copy(); ii = (np.arange(-40, 41) + i) % n0; g[ii] = 0; sec = float(g.max() / ng); gy = np.concatenate([p[:, 1] for p in gp]); py = np.concatenate([p[:, 1] for p in P]); gx = np.concatenate([p[:, 0] for p in gp]); px = np.concatenate([p[:, 0] for p in P])
    return wid, dict(dy=int(dy), dx=int(dx), match=float(f[i, j] / ng), second=sec, at0=float(f[0, 0] / ng), gy0=gy.min(), gy1=gy.max(), py0=py.min(), py1=py.max(), gx0=gx.min(), gx1=gx.max(), px0=px.min(), px1=px.max(), n_g=len(cur), zy0=zone[:, 1].min(), zy1=zone[:, 3].max())
if __name__ == "__main__":
    FS.prep(); V.SPEC = {}
    with get_context("fork").Pool(6) as pool: r = dict(pool.imap_unordered(one, [i for i in IDS if i in V.KM]))
    d = pd.DataFrame.from_dict(r, orient="index"); d.to_parquet(OUT); pd.set_option("display.width", 250); print(d.round(2).to_string())
