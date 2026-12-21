"""annotation vs our curves under a vertical scale: normalised cross-correlation of the curve signals x(y) (free horizontal scale / offset), grid of scales.   scalefit.py <ids file> <out> [pred frame env]"""
import os, sys; os.environ["RF_REP2"] = "0.7"; IDS = open(sys.argv[1]).read().split(); OUT = sys.argv[2]; sys.path.insert(0, "/workspace/scratch/fx"); sys.argv = ["x"]
import numpy as np, pandas as pd
from multiprocessing import get_context
import fastscore as FS
V, M = FS.V, FS.M; S = 4                                  # signal step: 4 px
def sig_gt(c):
    o = []
    for u in c:
        p = [np.asarray(q, float) for q in u if len(q) >= 2]
        if not p: continue
        y0, y1 = min(q[:, 1].min() for q in p), max(q[:, 1].max() for q in p); n = int((y1 - y0) // S) + 1
        if n < 300: continue
        s = np.full(n, np.nan)
        for q in p:
            a = M._sample_curve([q]); a = a[0] if isinstance(a, tuple) else a; i = ((a[:, 1] - y0) / S).astype(int); m = pd.Series(a[:, 0]).groupby(np.clip(i, 0, n - 1)).mean(); s[m.index.values] = m.values
        o.append((y0, pd.Series(s).interpolate(limit=20).values))
    return o
def sig_p(wid):
    ch = {}; W_ = V.L.windows_of(wid, V.KM[wid]); H = W_[-1]["ya"] + 1600; tr = []                                       # link kept candidates of neighbouring windows by their end positions
    for w in W_:
        for k in np.flatnonzero(w["prob"] >= .35):
            r = np.flatnonzero(w["lo"][k] >= 0)
            if len(r) < 200: continue
            x = w["lo"][k][r].astype(float) + w["hi"][k][r] + .5; s = np.full(400, np.nan); i = np.clip(r // 2, 0, 399); m = pd.Series(x).groupby(i).mean(); s[m.index.values] = m.values; s = pd.Series(s).interpolate(limit=12).values; best = None
            for t in tr:
                if t["ya"] == w["ya"] - 1600 and np.isfinite(t["e"]) and np.isfinite(s[:6]).any() and abs(t["e"] - np.nanmean(s[:6])) < 25 and (best is None or abs(t["e"] - np.nanmean(s[:6])) < best[0]): best = (abs(t["e"] - np.nanmean(s[:6])), t)
            if best: t = best[1]; t["s"].append(s); t["ya"] = w["ya"]; t["e"] = np.nanmean(s[-6:]) if np.isfinite(s[-6:]).any() else np.nan
            else: tr.append(dict(y0=w["ya"], ya=w["ya"], s=[s], e=np.nanmean(s[-6:]) if np.isfinite(s[-6:]).any() else np.nan))
    return [(t["y0"], np.concatenate(t["s"])) for t in tr if len(t["s"]) >= 2]
def ncc(a, b):                                            # a: template (no nan), b: long signal with nan; returns ncc for every lag
    n = len(a); L = len(b)
    if L < n: return None
    m = np.isfinite(b).astype(float); b0 = np.nan_to_num(b); nf = 1 << int(np.ceil(np.log2(L + n))); fa = np.conj(np.fft.rfft(a - a.mean(), nf)); one = np.conj(np.fft.rfft(np.ones(n), nf)); sb = np.fft.irfft(fa * np.fft.rfft(b0, nf), nf)[:L - n + 1]; c = np.fft.irfft(one * np.fft.rfft(m, nf), nf)[:L - n + 1]; s1 = np.fft.irfft(one * np.fft.rfft(b0, nf), nf)[:L - n + 1]; s2 = np.fft.irfft(one * np.fft.rfft(b0 ** 2, nf), nf)[:L - n + 1]
    v = np.maximum(s2 - s1 ** 2 / np.maximum(c, 1), 1e-3); r = sb / np.sqrt(v * ((a - a.mean()) ** 2).sum()); r[(c < .97 * n) | (v / n < 4.0)] = -1; return r
def one(wid):
    c, z = FS.SOL[wid]; G = sig_gt(M._parse_curves(c, ValueError, "gt")); P = sig_p(wid); o = []; T = 1000                # template: 4,000 px
    H = V.L.windows_of(wid, V.KM[wid])[-1]["ya"] + 1600
    hp = lambda s: s - pd.Series(s).rolling(301, center=True, min_periods=40).mean().values
    P2 = [(y, hp(s)) for y, s in P]
    for gi, (y0, s) in enumerate(sorted(G, key=lambda t: -len(t[1]))[:6]):
        s = hp(s); pos = [int(q) for q in np.linspace(0, max(0, len(s) - T), 5)]
        for a0 in sorted(set(pos)):
            t = s[a0:a0 + T]
            if len(t) < T or np.isfinite(t).mean() < .97 or np.nanstd(t) < 3: continue
            t = np.nan_to_num(t, nan=float(np.nanmean(t))); best = (-1, 0, 0, 0)
            for sc in np.arange(.80, 1.32, .004):
                tt = np.interp(np.arange(0, T, 1 / sc), np.arange(T), t)
                for pi, (yp, b) in enumerate(P2):
                    r = ncc(tt, b)
                    if r is None: continue
                    i = int(np.argmax(r))
                    if r[i] > best[0]: best = (float(r[i]), float(sc), float(yp + S * i), pi)
            o.append((wid, gi, float(y0 + S * a0), best[2], best[1], best[0]))
    return o
if __name__ == "__main__":
    FS.prep(); V.SPEC = {}
    with get_context("fork").Pool(9) as pool: r = pool.map(one, [i for i in IDS if i in V.KM], chunksize=1)
    d = pd.DataFrame([x for q in r for x in q], columns=["id", "g", "y_ann", "y_img", "scale", "ncc"]); d.to_parquet(OUT)
    for w, g in d.groupby("id", sort=False):
        t = g[g.ncc >= .8].sort_values("y_ann"); print(w, "templates", len(g), "ncc >= .8:", len(t), "|", " ".join(f"{int(a)}->{int(b)} x{c:.3f} ({m:.2f})" for a, b, c, m in t[["y_ann", "y_img", "scale", "ncc"]].values[:: max(1, len(t) // 7)]))
